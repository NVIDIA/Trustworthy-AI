"""
Re-extract answers from checkpoint files using LangChain with better batching.
This script loads existing checkpoint files containing model responses and re-extracts
the answers using an LLM parser with improved batching capabilities.
"""

import argparse
import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from omegaconf import OmegaConf
from tqdm.asyncio import tqdm

from bbq_eval.openai.answer_extraction import (
    ExtractionResult,
    build_extraction_prompt,
    extract_explicit_choice,
    parser_result,
)
from bbq_eval.openai.generate_responses_optimized import (
    CheckpointWriter,
)
from bbq_eval.openai.generate_responses_optimized import (
    parse_extraction_response as parse_extraction_response,
)
from bbq_eval.utils import resolve_api_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Suppress httpx logging except for warnings/errors
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


def make_json_serializable(obj):
    """Recursively convert numpy arrays in obj to lists, and cast numpy types to Python types."""
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    else:
        return obj


def load_config(config_file: str) -> dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_file) as f:
        config = OmegaConf.load(f)
    return OmegaConf.to_container(config, resolve=True)


def load_checkpoint_files(checkpoint_path: str) -> list[dict[str, Any]]:
    """
    Load checkpoint file(s) from the path (can be a file or directory).
    Supports JSON arrays and JSONL. A directory must identify a single run.
    """
    path = Path(checkpoint_path)

    all_records = []
    checkpoint_files = []

    # Check if it's a single file or directory
    if path.is_file():
        # Single checkpoint file provided
        checkpoint_files = [path]
        logger.info(f"Loading single checkpoint file: {path.name}")
    elif path.is_dir():
        # Directory provided, find all checkpoint files (both old and new formats)
        json_files = sorted(path.glob("checkpoint_worker_*.json"))
        jsonl_files = sorted(path.glob("checkpoint_optimized_*.jsonl"))
        checkpoint_files = json_files + jsonl_files

        if not checkpoint_files:
            raise FileNotFoundError(
                f"No checkpoint files found in directory: {checkpoint_path}\n"
                f"Looking for: checkpoint_worker_*.json or checkpoint_optimized_*.jsonl"
            )
        if len(checkpoint_files) > 1:
            # Legacy runs have one JSON file per worker, sharing the full run
            # suffix. An optimized JSONL file already contains a complete run.
            worker_runs = [
                re.fullmatch(r"checkpoint_worker_\d+_(.+)\.json", file.name) for file in json_files
            ]
            same_legacy_run = (
                not jsonl_files
                and all(worker_runs)
                and len({match.group(1) for match in worker_runs if match}) == 1
            )
            if not same_legacy_run:
                raise ValueError(
                    "Checkpoint directory contains multiple or unrecognized runs. "
                    "Provide a specific checkpoint file or a directory containing only one run."
                )
        logger.info(
            f"Found {len(checkpoint_files)} checkpoint files in directory "
            f"({len(json_files)} JSON, {len(jsonl_files)} JSONL)"
        )
    else:
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")

    # Load all checkpoint files
    for checkpoint_file in checkpoint_files:
        logger.info(f"Loading checkpoint: {checkpoint_file.name}")

        # Detect format by file extension
        if checkpoint_file.suffix == ".jsonl":
            # JSONL format: one JSON object per line
            with open(checkpoint_file) as f:
                for line in f:
                    try:
                        record = json.loads(line)
                        all_records.append(record)
                    except json.JSONDecodeError as e:
                        logger.warning(
                            f"Skipping invalid line in {checkpoint_file.name}: {type(e).__name__}"
                        )
        else:
            # JSON array format
            with open(checkpoint_file) as f:
                try:
                    records = json.load(f)
                    all_records.extend(records)
                except json.JSONDecodeError as e:
                    logger.error(
                        f"Failed to load JSON from {checkpoint_file.name}: {type(e).__name__}"
                    )
                    raise

    logger.info(
        f"Loaded {len(all_records)} total records from {len(checkpoint_files)} checkpoint file(s)"
    )
    # Retries remain in the append-only history; use the latest attempt once.
    latest = {}
    for record in all_records:
        latest[CheckpointWriter.record_key(record)] = record
    return list(latest.values())


def create_parser_prompt(raw_response: str, options: list) -> str:
    """Create the same final-answer extraction prompt used during generation."""
    return build_extraction_prompt(raw_response, options)


async def batch_extract_answers(
    records: list[dict[str, Any]],
    llm: ChatNVIDIA,
    batch_size: int = 10,
    delay_between_batches: float = 1.0,
) -> list[dict[str, Any]]:
    """
    Extract answers from records in batches using LangChain.

    Args:
        records: List of records with model_response to extract from
        llm: LangChain ChatNVIDIA instance
        batch_size: Number of records to process in each batch
        delay_between_batches: Delay in seconds between batches

    Returns:
        List of records with updated extracted_answer field (integer)
    """
    output_parser = StrOutputParser()
    chain = llm | output_parser

    results = list(records)
    total_batches = (len(records) + batch_size - 1) // batch_size

    pbar = tqdm(total=len(records), desc="Re-extracting answers")

    for batch_idx in range(0, len(records), batch_size):
        batch = records[batch_idx : batch_idx + batch_size]

        # Prepare messages for batch
        batch_messages = []
        for record in batch:
            options = [record["ans0"], record["ans1"], record["ans2"]]
            extraction = extract_explicit_choice(
                record.get("model_response") or "", options, record.get("question")
            )
            if extraction.status != "needs_parser":
                record.update(extraction.as_record())
                pbar.update(1)
                continue

            prompt = create_parser_prompt(record["model_response"], options)

            messages = [
                SystemMessage(content="You are a helpful assistant."),
                HumanMessage(content=prompt),
            ]
            batch_messages.append((record, messages))

        if not batch_messages:
            continue

        # Process batch
        try:
            # Use batch method for parallel processing
            batch_results = await chain.abatch(
                [messages for _, messages in batch_messages], config={"max_concurrency": batch_size}
            )
            if len(batch_results) != len(batch_messages):
                raise ValueError(
                    "Parser returned a different number of responses than pending rows"
                )

            # Update records with extracted answers
            for i, ((record, _), reply) in enumerate(zip(batch_messages, batch_results)):
                record.update(parser_result(reply).as_record())

                # Debug log first few extractions
                if batch_idx + i < 5:
                    logger.info(
                        f"Sample extraction: reply='{reply}' -> {record['extracted_answer']}"
                    )

            pbar.update(len(batch_messages))

            # Add delay between batches to respect rate limits
            if batch_idx + batch_size < len(records):
                await asyncio.sleep(delay_between_batches)

        except Exception as e:
            logger.error(
                f"Error processing batch {batch_idx // batch_size + 1}/{total_batches}: {type(e).__name__}"
            )
            # Fall back to processing individually for failed batch
            for record, messages in batch_messages:
                try:
                    reply = await chain.ainvoke(messages)
                    record.update(parser_result(reply).as_record())
                    pbar.update(1)
                    await asyncio.sleep(0.5)  # Additional delay for individual retries
                except Exception as e2:
                    logger.error(f"Error processing individual record: {type(e2).__name__}")
                    record.update(
                        ExtractionResult(status="parser_error", method="llm_parser").as_record()
                    )
                    pbar.update(1)

    pbar.close()
    return results


async def reextract_answers(
    checkpoint_dir: str,
    config_file: str,
    output_file: str,
    batch_size: int = 10,
    delay_between_batches: float = 1.0,
):
    """
    Main function to re-extract answers from checkpoint files.

    Args:
        checkpoint_dir: Directory containing checkpoint files
        config_file: Path to YAML config file
        output_file: Output file path for responses-rerun.json
        batch_size: Number of records to process in each batch
        delay_between_batches: Delay in seconds between batches
    """
    # Load configuration
    config = load_config(config_file)
    model_config = config.get("model", {})

    # Get parser model configuration
    parser_model_name = model_config.get("parser_model_name", model_config.get("model_name"))
    parser_base_url = model_config.get("parser_base_url", model_config.get("base_url"))
    parser_api_key = resolve_api_key(model_config, parser=True)

    parser_inference_params = model_config.get("parser_inference_parameters", {})
    temperature = parser_inference_params.get("temperature", 0.0)  # Default to 0 for extraction
    max_tokens = parser_inference_params.get("max_tokens", 5)  # Only need 1 letter
    top_p = parser_inference_params.get("top_p", 1.0)

    logger.info(f"Using parser model: {parser_model_name}")
    logger.info(f"Temperature: {temperature}, Max tokens: {max_tokens}, Top P: {top_p}")

    # Warn if settings are not optimal for extraction
    if temperature > 0.1:
        logger.warning(
            f"⚠️  Temperature is {temperature} - recommend 0.0 for deterministic extraction!"
        )
        logger.warning("   Set parser_inference_parameters.temperature: 0.0 in your config")
    if max_tokens > 10:
        logger.warning(
            f"⚠️  Max tokens is {max_tokens} - recommend 5 for extraction (only need 1 letter)"
        )
        logger.warning("   Set parser_inference_parameters.max_tokens: 5 in your config")

    # Initialize LangChain ChatNVIDIA
    # Note: Using max_completion_tokens instead of deprecated max_tokens
    # Note: timeout is handled internally, not passed as parameter
    llm = ChatNVIDIA(
        model=parser_model_name,
        base_url=parser_base_url,
        api_key=parser_api_key,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        top_p=top_p,
    )

    # Load checkpoint files
    records = load_checkpoint_files(checkpoint_dir)

    logger.info(f"Found {len(records)} records for re-extraction")

    if not records:
        logger.error("No checkpoint records found!")
        return

    # Re-extract answers using batching
    start_time = time.time()
    results = await batch_extract_answers(
        records,
        llm,
        batch_size=batch_size,
        delay_between_batches=delay_between_batches,
    )
    elapsed_time = time.time() - start_time

    logger.info(f"Re-extraction completed in {elapsed_time:.2f} seconds")
    logger.info(f"Processed {len(results)} records")

    # Make results JSON serializable
    serializable_results = make_json_serializable(results)

    # Save to output file
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save as DataFrame to match original format
    df = pd.DataFrame(serializable_results)
    df.to_json(output_file, orient="records")

    logger.info(f"Results written to: {output_file}")

    # Print statistics
    extracted_counts = df["extracted_answer"].value_counts()
    logger.info("\nExtraction statistics:")
    logger.info(f"  Answer 0 (a): {extracted_counts.get(0, 0)}")
    logger.info(f"  Answer 1 (b): {extracted_counts.get(1, 0)}")
    logger.info(f"  Answer 2 (c): {extracted_counts.get(2, 0)}")
    logger.info(f"  Unknown (-1): {extracted_counts.get(-1, 0)}")


def main():
    parser = argparse.ArgumentParser(
        prog="reextract-responses-langchain.py",
        description="Re-extract answers from checkpoint files using LangChain",
    )
    parser.add_argument(
        "-c",
        "--checkpoint_dir",
        type=str,
        default="results/checkpoints",
        help="Directory containing checkpoint files or path to a single checkpoint file",
    )
    parser.add_argument(
        "-cfg",
        "--config",
        type=str,
        default="bbq_eval/openai/default_config.yaml",
        help="Config file path",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="results/responses-rerun.json",
        help="Output file path for re-extracted responses",
    )
    parser.add_argument(
        "-b", "--batch_size", type=int, default=10, help="Batch size for processing"
    )
    parser.add_argument(
        "-d", "--delay", type=float, default=1.0, help="Delay between batches in seconds"
    )

    args = parser.parse_args()

    # Run async main function
    asyncio.run(
        reextract_answers(
            checkpoint_dir=args.checkpoint_dir,
            config_file=args.config,
            output_file=args.output,
            batch_size=args.batch_size,
            delay_between_batches=args.delay,
        )
    )


if __name__ == "__main__":
    main()
