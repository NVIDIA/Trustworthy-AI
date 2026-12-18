## Dataset Description: <br>
The American Sign Language (ASL) 1000 dataset includes 11,890 video recordings, featuring:

- High-fidelity, diverse ASL video data <br>
- Extracted images from video structured for training <br>
- Consolidated JSONL manifests with annotated hand landmarks, body poses and facial meshes pre-purposed for ASL sign recognition <br>

This dataset is comprised of video recordings from submissions to the [Signs platform](signs-ai.com). All contributions were subject to the following terms, located on the platform: [NVIDIA Data Collection for American Sign Language](https://signs-ai.com/datacollectionterms). Every submission was reviewed by a Technical Advisory Team of Deaf experts, who ensured that the hand and finger positions, as well as their movements, were accurate and proficient. <br>

The data was processed using MediaPipe, an automated pipeline to extract and process key frames, hand landmarks, and pose landmarks from ASL videos, and subsequently annotated in [SuperAnnotate](https://github.com/NVIDIA/Trustworthy-AI/blob/main/ASL%20Developer%20Community/get-onboarded-with-superannotate.md). For more information on the data processing pipeline, please visit [this link](https://github.com/NVIDIA/Trustworthy-AI/tree/main/ASL%20Developer%20Community). 

ASL 1000 is a continuously expanding dataset that is publicly released each month to enable partners and customers to develop applications that can help bridge the communication barrier between the larger Deaf and hearing communities. As of December 2026, approximately 170 individuals receive the dataset each month. <br>

This dataset is ready for commercial or non-commercial use.

## Dataset Owner(s): <br>
NVIDIA Corporation <br> 

## Dataset Creation Date: <br>
2025-12-01 <br>

## Versioning: <br>
ASL 1000_v2.0 <br>

Previous Version: No previous version <br>

## License/Terms of Use: <br>
[NVIDIA Data License Agreement](https://github.com/NVIDIA/Trustworthy-AI/blob/main/ASL%20Developer%20Community/NVIDIA%20Data%20License%20for%20ASL%20Project.pdf)

## Intended Usage: <br>
To enable customers and partners to further the development of accessible technology. As such, this dataset is publicly available to enable third-parties to develop applications that can be instructive and helpful for this shared purpose. For more information, please visit [Signs](https://signs-ai.com/).

## Dataset Characterization <br>
** Data Collection Method <br>
* [Manually-Collected] <br>

** Labeling Method <br>
* [Hybrid: Manually-Labeled, Automated] <br>

## Dataset Format <br>
Video: .webm <br>
Image: jpg <br>
Annotations: JSONL <br>

## Dataset Quantification <br>
Record Count - 11,890 videos <br>
Feature Count - Hand Pose (21 hand landmarks per hand), Body Pose (33 landmarks), Face (468 landmarks) <br>
Measurement of Total Data Storage: 13.67 GB <br>
Average video size: 1.15 MB.

## References <br>
For guidance on how to sign up for the ASL 1000 dataset, please visit [this link](https://www.nvidia.com/en-us/gated-resources/trustworthy-ai-american-sign-language/dataset/). 

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal developer teams to ensure this dataset meets requirements for the relevant industry and use case and addresses unforeseen product misuse. 

Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).  
