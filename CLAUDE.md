<!-- claude-env-setup:start -->
# Session Management

This project uses [claude_env_setup](https://github.com/user/claude_env_setup) for session continuity.

## Auto-Resume (READ THIS ON EVERY NEW SESSION)

At the start of every new session:

1. **Check for handoffs**: Read the latest handoff file if one exists and is recent:
   ```bash
   python -m claude_env_setup handoff latest
   ```
   If a handoff exists, summarize the current state and continue from where it left off.

2. **Check session history**: List recent sessions to understand project context:
   ```bash
   python -m claude_env_setup archive list --last 3
   ```

3. **Context-aware recall**: If you're about to work on specific files, check if there's prior session history for them:
   ```bash
   python -m claude_env_setup archive search "<filename or topic>"
   ```

## Available Commands

- `/project:handoff` - Create a context handoff before ending this session
- `/project:archive-session` - Archive this session's work for future reference
- `/project:search-archive <query>` - Search past session archives
- `/project:recall [query]` - Recall context from previous sessions
- `/project:status` - Show current session status and recent history

## Session Hygiene

- Before ending a long session, run `/project:archive-session` to save your work
- If context is getting heavy (80+ tool calls), run `/project:handoff` to continue in a fresh session
- Key decisions and rationale are automatically preserved across sessions
<!-- claude-env-setup:end -->
