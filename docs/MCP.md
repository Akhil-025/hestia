# Hestia as a toolbox for other AI apps (MCP)

AI apps on your laptop, such as Claude, Claude Code or Cursor, can use Hestia. MCP (Model Context Protocol) is the common plug for that.

## Connect one

1. Start Hestia: `python main.py`
2. In a second window, in her folder:

| App | Command |
|---|---|
| Claude desktop app | `python scripts/hestia_mcp.py --setup claude` |
| Claude Code | `python scripts/hestia_mcp.py --setup claude-code` |
| Cursor | `python scripts/hestia_mcp.py --setup cursor` |
| Another app | `python scripts/hestia_mcp.py --setup myapp` prints the settings to paste |

3. Close the app completely (in the Claude app: also from the tray) and open it again.
4. Ask it: *"With Hestia, compare a Rankine cycle at 80 bar and 500 °C for condenser pressures of 0.05 to 0.3 bar, and check your answer."*

`--test` tries the connection, `--apps` lists the apps, `--remove claude` shuts one out. Each app has a key of its own. Your old settings are kept beside
the new ones, ending in `.before-hestia`.

## What an app can do

It sees six tools, not a thousand, because every tool in the menu costs part of its attention and your money.

| Tool | For |
|---|---|
| `hestia_find` | finds the right ability among all that are open |
| `hestia_do` | uses it |
| `hestia_script` | combines up to 20 uses in one call, such as a comparison over many values |
| `hestia_check` | checks a text: sums, unit conversions, and whether each number stands in the answer it refers to |
| `hestia_ask_owner` | asks you something while it works |
| `hestia_result` | fetches an answer that took longer |

Every answer carries a receipt such as `[H-7K2Q]`. An AI that quotes it can be checked against what was really calculated.

## What it can see of yours

Nothing, until you open it. You tell Hestia, in words or by typing:

| You say | Then |
|---|---|
| (nothing) | calculators, materials, units, prices, papers and web search only |
| "let AI apps calculate with my money" | it can ask "is it more than 15,000?" or "how large?" and gets *yes* or *between 10,000 and 20,000*, never the number |
| "let AI apps read my calendar" | it reads it, with names, contacts, places and numbers replaced by `[[private-1]]` |
| "let AI apps change my tasks" | it may ask for a change; each one waits until you say "approve request 3" |
| "close my calendar for AI apps" | closed again |
| "which AI apps are connected" | the apps, and what is open |
| "what are the AI apps waiting for" | requests that wait for you; "refuse request 3", "answer request 4: the blue one" |
| "show me what AI apps got" | the latest, word for word; all of it is in `data/mcp/given.jsonl` |

Passwords, photos, security, her own settings, running code and controlling the screen stay closed whatever anybody says. An app can't approve its own request.

## Know the limits

- **Reading is not secret.** What an app reads goes to the company behind it. Hestia hides what she knows or recognises. A name she never heard, an amount, or the title of
  a meeting can go through. Calculating gives away less.
- **Calculating gives away a little each time**, so a part allows 40 answers a day for each app. Somebody who uses all 40 cleverly can still find out a number.
- A script can't show a sealed value, search the web with it, or let it decide whether to search.
- Only apps on this laptop can connect. The web pages of ChatGPT, Gemini and Claude can't, and that is on purpose: Hestia would have to be open to the internet.
- She must be running. If she isn't, the app says so.

## Settings

```yaml
mcp_server:
  enabled: true
  read: {chronos: masked, pluto: sealed}
  change: [artemis]
```

What you say to Hestia counts more than the file. Under the hood: both the newest version of the protocol (2026-07-28) and the older ones with a handshake, over
`http://127.0.0.1:5000/mcp` with `Authorization: Bearer <key>`, or through `scripts/hestia_mcp.py`. The code is in `core/mcp/`.
