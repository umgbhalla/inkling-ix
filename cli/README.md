# ix-chat

A chat window for Inkling-2-Mini Instruct on the engine in this repo. Built with [tui](https://github.com/vercel-labs/tui) by Vercel Labs.

You need Node 24 or newer, [uv](https://docs.astral.sh/uv/), and an engine set up with `engine/setup_instruct.sh` (see the [main README](../README.md)).

```sh
ln -s "$PWD/cli/ix-chat" ~/.local/bin/ix-chat                      # any folder in your PATH
ix-chat --model /path/to/Inkling-2-Mini --drafter /path/to/model.safetensors    # the paths are remembered

ix-chat                      # a new chat
ix-chat "why is the sky blue?"
ix-chat --continue           # the newest chat of this folder
ix-chat --resume             # choose from all chats
git diff | ix-chat -p "review this"       # no window, prints the answer
ix-chat -p -c "and shorter?"              # goes on with that chat
```

## Keys

| | |
|---|---|
| enter | sends. While an answer is written, the message waits for its turn |
| ctrl+j, shift+enter | a new line. A paste keeps its lines |
| esc | stops the answer. `/more` goes on with it, or just write something else |
| ctrl+c | stops the answer, then clears the message, then quits |
| ctrl+t | shows or folds the thinking |
| ctrl+g | the debug view: raw text, last tokens, what the engine read again, drawing times |
| page up, page down, wheel | scroll. The view follows new text only while you are at the end |
| up, down | earlier messages |

`/help` lists the commands: `/new /resume /more /retry /undo /copy /think /effort /temp /debug /mouse /quit`.
To select text with the mouse, hold shift (option in iTerm2 and Terminal), or switch with `/mouse`.

## How it works

```text
src/main.ts     options, processes, the terminal
src/chat.ts     the window: state, keys, drawing            text
bridge.py       sessions, tokenizer, stopping             ↕ JSON lines
engine/ix chat  the model                                   token ids
```

- **A chat is its token ids.** `~/.inkling/chats/ID.jsonl` holds exactly what the model has read and written. Nothing is tokenised twice, so a chat that is opened again goes on from the same text.
- **Only new text is read.** In an open window the engine keeps the chat in memory. After a restart it reads the whole chat once, with your next message.
- **Saved while it writes.** Every piece of an answer is added to the file at once. After a crash the chat opens with what was there. Two windows cannot write to the same chat.
- **Stopping** works between pieces of 64 tokens, because the engine cannot be interrupted inside one. The text is the same as without pieces. Pieces of 64 ran at 78 to 79 tokens/s and pieces of 128 to 512 at 77 to 82, in the first two of three rounds [M]. The third round scattered more, and another program used the CPU, so only a large cost is ruled out. A new message behind a stopped answer closes the answer properly first, and the engine reads the chat again.
- The chats are plain text on your disk, readable only by you. Nothing leaves the Mac.

**Limits:** 16,384 tokens per chat, about 45 to 54 KB of text or code, thinking included. `--room 65536` allows more, up to 524,288, and must be given again when you open that chat. One answer stops at 4,096 tokens, `/more` goes on.

It is a chat, not an agent: the model cannot read files or run commands.

## Tests

No model and no GPU needed:

```sh
cd cli && npm ci && npm run typecheck && npm test
uv run --no-project --with tokenizers==0.23.1 python test/bridge_test.py
```
