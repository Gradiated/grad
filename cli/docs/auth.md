# Authenticate

- For a headless job, inject `GRADIATED_API_KEY` from its secret store. Use a workspace API key with the scopes the job needs.
- For a human session from SSH, run `grad login --device --no-browser` and open the printed verification URL on another device.
- Run `grad whoami --json` to confirm the workspace. Use `grad config show --json` to check the server and credential source.
- For self-hosted training, set `GRADIATED_BASE_URL` to the server's origin or use a saved profile.
- For the hosted MCP training tools, sign in with OAuth and select a workspace, or configure a workspace API key as the MCP client's bearer credential. See `grad tools list --json` for available operations.
