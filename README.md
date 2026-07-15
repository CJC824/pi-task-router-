# pi-task-router

Pi extension that automatically routes coding tasks to different models based on task complexity.

## Features

- Classifies tasks as `low`, `medium`, or `high`
- Uses local heuristics for simple tasks
- Uses a classifier model for more complex tasks
- Routes requests to a primary model with automatic fallback
- Supports manual tier pinning
- Optionally runs GitNexus architecture-impact analysis for high-complexity tasks
- Persists router state in the Pi session

## Installation

Copy `extensions/router.ts` into one of Pi's extension directories:

```bash
mkdir -p ~/.pi/agent/extensions
curl -o ~/.pi/agent/extensions/router.ts \
  https://raw.githubusercontent.com/CJC824/pi-task-router-/main/extensions/router.ts
```

Or clone the repository and copy the file:

```bash
git clone https://github.com/CJC824/pi-task-router-.git
cp pi-task-router-/extensions/router.ts ~/.pi/agent/extensions/
```

Restart Pi, or use `/reload` if the extension is already installed.

## Usage

The router uses `task-router/auto` as the active model. Available commands:

```text
/router status
/router on
/router off
/router pin high
/router pin medium
/router pin low
/router pin auto
```

Changing to another model manually disables automatic routing. Run `/router on` to enable it again.

## Required model configuration

The extension currently expects these provider and model names:

- Provider: `task-router`
- Target provider: `weex-prod`
- `gpt-5.6-luna`
- `gpt-5.6-terra`
- `gpt-5.6-sol`

The target provider and models must be configured in Pi before routing can work. The classifier uses `weex-prod/gpt-5.6-luna`.

## Optional GitNexus integration

For architecture-impact analysis, install the `gitnexus` command and make sure it is available in `PATH`:

```bash
gitnexus --help
```

If GitNexus is unavailable, routing still works; the architecture analysis step is skipped.

## License

Add a license before publishing for wider reuse.
