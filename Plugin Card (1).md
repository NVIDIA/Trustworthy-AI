# [Insert Name Here] [Plugin]

[Do not restate content that lives in a linked Agent Card or Skill Card. Link to it. This card covers what only exists at the plugin level: packaging, the component inventory, MCP servers and hooks (which have no card of their own), aggregate permissions, data flow, and package integrity.]

## Description:
[Describe what this plugin does in one sentence, including supporting image/video and/or reference blog/article as available.  For instance, _______ [insert name of plugin] _______ [insert verb] _______.]

[This plugin is ready for commercial or non-commercial use.] OR [This plugin is for research and development only.] OR [This plugin is for demonstration purposes and not for production usage.]

[This plugin is ready for internal/external use.]

## Third-Party Community Consideration [(Insert for Non-NVIDIA Third-Party Community Plugins)]
This plugin is not owned or developed by NVIDIA. This plugin has been developed and built to a third-party's requirements for this application and use case; see link to Non-NVIDIA [(Insert Name) Plugin Card](Insert Link).

## Owner:
[Insert Name Here]

### License/Terms of Use:
[Insert Link Here]
[State the governing license for the package as a whole. Component licenses that differ are listed under Plugin Components.]

## Use Case:
[Answer who [Employees (IT Enterprise Agents), External (Open Sourced Agents)], Developers (Coding Agents) would be expected to use this plugin and for what.]

### Compatible Agents:
* [Claude Code]
* [Codex]
* [Cursor]
* [OpenCode]
* [OpenClaw]
* [Hermes]
* [Insert Agent Name Not Listed Above]

[Mark each agent as tested or as expected to work by specification conformance only.]

### Release Management:
[Answer how this plugin is exposed for use/download.]
Github [Insert MM/DD/YYYY] via [URL]
OCI Registry [Insert MM/DD/YYYY] via [URL]
Marketplace [Insert Name] [Insert MM/DD/YYYY] via [URL]
Other [Insert MM/DD/YYYY] via [URL]

### Deployment Geography for Use:
[Insert Global: Asia-Pacific (APAC); Europe, Middle East, and Africa (EMEA); Latin America (LATAM), North America (NAM), and/or specific countries.]

## Plugin Package:
**Package Format:** [Agent Plugins Specification vX.X.X] OR [Agent-specific format (e.g., Claude Code plugin, Codex plugin)] OR [Both]
**Manifest Location(s):** [plugin.json] [.claude-plugin/plugin.json] [.codex-plugin/plugin.json] [Insert Other]
**Package Unit:** [Directory] [OCI Artifact] [Archive] [Insert Other]
**Client Extension Namespace(s):** [Insert reverse-domain namespace(s), e.g. com.example.client, or None]
**Directory Layout:**
```
[Insert tree of the shipped plugin directory, e.g.
 plugin.json
 skills/<name>/SKILL.md
 mcp.json
 <namespace>/hooks/ ]
```

## Plugin Components:
[List every component type the plugin ships. State "None" for types not included. Do NOT leave blank.]

### Skills:
| Skill | Skill Card | Skill Version (Signing Identifier) |
|---|---|---|
| [Insert Skill Name] | [Link to Skill Card] | [Insert] |

### Agents:
| Agent | Agent Card |
|---|---|
| [Insert Agent Name, or None] | [Link to Agent Card] |

### MCP Servers:
[MCP servers have no card of their own. Describe each one here.]

| Server | Transport | Command / URL | Owner | Credential | Operations Allowed |
|---|---|---|---|---|---|
| [Insert Name, or None] | [stdio] [streamable-http] [sse] | [Insert] | [NVIDIA / Third-Party (Insert Name)] | [API key / OAuth Token / Cloud Credentials / Service Account / None / Other] | [Create / Read / Update / Delete / Execute / Search / Web Search] |

[For each remote server, state whether the endpoint is HTTPS and whether headers carry secrets. Headers in the package are visible data and must not hold real secrets. For each stdio server, state the binary or script launched and its source.]

### Hooks:
[Hooks run code automatically on agent events and have no card of their own. Describe each one here.]

| Hook | Trigger Event | What It Executes | Blocks or Modifies Agent Action |
|---|---|---|---|
| [Insert Name, or None] | [Insert] | [Insert] | [Yes / No: describe] |

### Commands, Rules, and Other Client-Specific Components:
[Insert Name and client, or None]

### Bundled Dependencies:
[List third-party packages, binaries, containers, or models the plugin bundles or downloads at runtime, with versions. Link to an SBOM where available. Link to the model card for any model the plugin calls.]

## Requirements / Dependencies:
Requires API Key or External Credential: [Yes / No / Optional / Not Specified]
Credential Type(s): [API key, OAuth Token, Cloud Credentials, Service Account, None, Other [Specify]]
Credential Supplied By: [User / Platform / Plugin Environment / Other [Specify]]

Do not include secrets in prompts/logs/output or in the package (`plugin.json`, `mcp.json`, headers, env); use least-privilege credentials; rotate keys as appropriate.

**Runtime Environment:** [Uses PLUGIN_ROOT] [Uses PLUGIN_DATA] [Other environment variables: Insert]
**Network Access Required:** [None] [List destinations]
**Subprocess Execution:** [Yes: describe] [No]
**File System Access:** [Read: Insert paths] [Write: Insert paths] [None]

## Capability and Permission Summary:
[Aggregate across all components, including MCP servers and hooks. This must be at least as permissive as the most permissive component. Do NOT understate a component's capabilities here.]

**Operations Allowed:** Create [Specify New], Read [Specify from Source], Update [Specify], Delete [Specify], Execute [Specify], Search [Specify], Web Search [Specify]
**Changes Host Agent Autonomy:** [No] OR [Yes: describe the hook or trigger and its effect]

## Known Technical Limitations:
[Plugin-level limitations only, such as components that work in one agent but not another. Component limitations live in the linked cards. Do NOT leave blank or put "Not Applicable"/"N/A."]

## Known Risks and Mitigations:
Risk: Skills and tool descriptions bundled in a plugin can introduce incorrect, misleading, or malicious guidance into the agent's context.
Mitigation: Review and scan the plugin and every component before deployment.

Risk: MCP servers and hooks can execute code and reach external systems with the user's or agent's authority.
Mitigation: [Describe sandboxing, allow-listing, egress controls, and human approval for each.]

Risk: [Insert risk specific to the bundle: what would happen if the components together did not work as intended?]
Mitigation: [Insert mitigation]

[Risks of individual skills and agents live in the linked cards. Do NOT leave blank or put "Not Applicable"/"N/A."]

## Disable and Revoke:
[Describe how to disable or uninstall the plugin and revoke any credentials it holds. Measured Time to Effect: ___ s (target ≤ 300 s)]

## Data Flow and Security:
**Logging and Traceability:** [Describe where user data is logged, including by bundled MCP servers and hooks.]
**Data Persisted by Plugin (PLUGIN_DATA or equivalent):** [Describe or None]
**Data Sent to External Services:** [Describe or None]

**Database Name:** [Insert Name Here]
**Database Type**
**[ ] Commercial**
**[ ] Confidential**
**[ ] Internal**
**[ ] Open-Source**
**[ ] Proprietary**
**[ ] Public**
**[ ] Regulated**
**[ ] None**

**Security Controls**
[Authorization (including human-in-the-loop) needs to be added]

**Exposure to Threats**
**[ ] External API/Connector/Service**
**[ ] Internal API/Connector/Service**
**[ ] Agent-to-Agent Inbound**
**[ ] Unattended / Scheduled Execution**
**Exceptions:** [List every deviation from the above with exception ID, approver, sunset date.]

## Testing Completed:
**[ ] Plugin Static Analysis / Scan**
**[ ] MCP Server Security Review**
**[ ] Dependency / SBOM Review**
**[ ] Network Security**
**[ ] Product Security**

[Red-teaming and evaluation results for agents and skills live in the linked cards. If the plugin was evaluated as a whole (e.g., discoverability or security of the bundle), describe the agents, tasks, metrics, and results here; otherwise state "Components evaluated individually; see linked cards."]

## Plugin Version(s):
**Version:** [Insert vX.X.X matching manifest `version`; use a unique identifier if multiple variants exist]
**Signing Identifier:** [Insert]
**Content Digest:** [Insert digest of the package, e.g., OCI manifest digest]
**Signature / Provenance:** [Insert link or None]

## Reference(s) (Leave Blank If None):
[Provide list of reference(s), link(s) to the publication/paper/article, associated works, and other technical documentation where relevant.  Links to Agent Cards, Skill Cards, and model cards underpinning the plugin go here; please make sure version is properly annotated.]

## Ethical Considerations:
[Insert Name of Company] believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal team to ensure this plugin meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report quality, risk, security vulnerabilities or AI Concerns [insert name of link for follow-up](insert link for follow-up)].
