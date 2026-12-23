// ix-chat: starts the engine through bridge.py and opens the chat window.
import { type ChildProcess, spawn } from "node:child_process"
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { homedir } from "node:os"
import { join, resolve } from "node:path"
import { parseArgs } from "node:util"
import { runApp } from "tui"
import { createChat, type Event } from "./chat.ts"

const USAGE = `usage: ix-chat [options] [first message]

  -c, --continue       goes on with the newest chat of this folder
  -r, --resume [ID]    opens a chat: the one with this id, or a list to choose from
  -p, --print          no window: prints the answer and ends. Works with -c and -r ID, and reads a pipe
      --effort X       how much it thinks, 0 to 0.99 (0.9)
      --temp X         0 picks the likeliest token, 1 draws from the model's own odds (0)
      --seed N         the same seed, text and temperature give the same answer
      --room N         most tokens in one chat (16384)
      --debug          opens the debug view
      --log FILE       writes everything the engine side says to FILE
      --model DIR      Inkling-2-Mini Instruct           These three are remembered
      --drafter FILE   the drafter by RedHatAI
      --build DIR      the engine, set up with engine/setup_instruct.sh
`
const root = resolve(import.meta.dirname, "../..")
const home = process.env.IX_HOME ?? join(homedir(), ".inkling")

function fail(message: string): never {
  console.error(message)
  process.exit(2)
}

// --resume may stand alone
const argv = process.argv.slice(2)
const at = argv.findIndex((a) => a === "-r" || a === "--resume")
if (at >= 0 && !/^\d{8}-\d{6}-/.test(argv[at + 1] ?? "")) {
  argv.splice(at, 1, "--choose")
}
const string = { type: "string" } as const
const flag = { type: "boolean" } as const
let parsed
try {
  parsed = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      continue: { ...flag, short: "c" }, resume: { ...string, short: "r" }, choose: flag, print: { ...flag, short: "p" }, help: { ...flag, short: "h" },
      effort: string, temp: string, seed: string, room: string, debug: flag, log: string, model: string, drafter: string, build: string,
    },
  })
} catch (e) {
  fail(`${(e as Error).message}\n\n${USAGE}`)
}
const { values: o, positionals } = parsed
if (o.help) {
  console.log(USAGE)
  process.exit(0)
}
if ([o.continue, o.resume, o.choose].filter(Boolean).length > 1) {
  fail("Choose one: --continue or --resume.")
}
const within = (name: string, value: string | undefined, low: number, high: number) => {
  if (value !== undefined && !(value.trim() && Number(value) >= low && Number(value) <= high)) {
    fail(`--${name} takes a number from ${low} to ${high}.`)
  }
}
within("effort", o.effort, 0, 0.99)
within("temp", o.temp, 0, 100)
within("seed", o.seed, 0, 2 ** 32 - 1)
within("room", o.room, 512, 524288) // the most the engine takes

const file = join(home, "config.json")
const config: Record<string, string> = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : {}
for (const name of ["model", "drafter", "build"] as const) {
  if (o[name]) {
    config[name] = resolve(o[name])
  }
}
const build = config.build ?? join(root, "engine/build-instruct")
if (!config.model) {
  fail(`Where is the model? Say it once: ix-chat --model /path/to/Inkling-2-Mini --drafter /path/to/model.safetensors`)
}
for (const path of [join(config.model, "tokenizer.json"), join(build, "ix"), ...(config.drafter ? [config.drafter] : [])]) {
  if (!existsSync(path)) {
    fail(`Not found: ${path}`)
  }
}
mkdirSync(home, { recursive: true, mode: 0o700 })
if (o.model || o.drafter || o.build) {
  writeFileSync(file, `${JSON.stringify(config, null, 2)}\n`, { mode: 0o600 })
}

const args = ["run", "--no-project", "-q", "--with", "tokenizers==0.23.1", "python", join(root, "cli/bridge.py"),
  "--model", config.model, "--build", build, "--sessions", join(home, "chats")]
for (const name of ["effort", "temp", "seed", "room"] as const) {
  if (o[name] !== undefined) {
    args.push(`--${name}`, o[name])
  }
}
if (o.resume) {
  args.push("--open", o.resume)
}
if (o.continue) {
  args.push("--last")
}
const bridge: ChildProcess = spawn("uv", args, {
  stdio: ["pipe", "pipe", "pipe"],
  detached: true, // ctrl+c and closing the terminal reach it through its input, so that it can finish the file
  env: config.drafter ? { ...process.env, IX_DRAFTER: config.drafter } : process.env,
})
let trouble = ""
bridge.stderr!.setEncoding("utf8").on("data", (s: string) => (trouble = (trouble + s).slice(-2000)))
bridge.stdin!.on("error", () => {}) // its end is reported below
const send = (job: Record<string, unknown>) => bridge.stdin!.write(`${JSON.stringify(job)}\n`)

function listen(receive: (e: Event) => void) {
  let rest = ""
  let ended = false
  const end = (why: string) => {
    if (!ended) {
      ended = true
      receive({ on: "error", fatal: true, text: why.trim() || "The engine side has stopped." })
    }
  }
  bridge.stdout!.setEncoding("utf8").on("data", (s: string) => {
    const lines = (rest + s).split("\n")
    rest = lines.pop() ?? ""
    for (const line of lines) {
      if (o.log) {
        appendFileSync(o.log, `${line}\n`, { mode: 0o600 })
      }
      const e = JSON.parse(line) as Event
      ended ||= Boolean(e.fatal)
      receive(e)
    }
  })
  bridge.on("error", (e) => end(`uv did not start: ${e.message}`))
  bridge.on("close", () => end(trouble))
}
const closed = new Promise<void>((done) => bridge.once("close", () => done()))

if (o.print || !process.stdout.isTTY) {
  let message = positionals.join(" ")
  if (!process.stdin.isTTY) {
    let piped = ""
    for await (const chunk of process.stdin.setEncoding("utf8")) {
      piped += chunk
    }
    message = [message, piped.trim()].filter(Boolean).join("\n\n")
  }
  if (!message) {
    fail("--print needs a message.")
  }
  let begun = false
  let code = 0
  listen((e) => {
    if (e.on === "text" && e.kind === "answer") {
      process.stdout.write(e.add)
    } else if (e.on === "begin") {
      begun = true
    } else if (e.on === "error" && (e.fatal ? !begun || code === 0 : true)) {
      if (!(e.fatal && !bridge.stdin!.writable)) {
        console.error(e.text)
        code = 1
        if (begun || e.fatal) {
          bridge.stdin!.end()
        }
      }
    } else if (e.on === "end") {
      process.stdout.write("\n")
      if (e.why !== "stop") {
        console.error(e.why === "room" ? "[the chat is full]" : "[cut]")
      }
      bridge.stdin!.end()
    }
  })
  send({ do: "send", text: message })
  process.on("SIGINT", () => bridge.stdin!.end())
  await closed
  process.exit(code)
}

let timer: ReturnType<typeof setTimeout> | null = null
const chat = createChat(
  {
    send,
    now: () => performance.now(),
    quit: () => app.stop(),
    redraw: () => {
      timer ??= setTimeout(() => {
        timer = null
        app.redraw()
      }, 33)
    },
  },
  { debug: o.debug },
)
const app = runApp({ view: chat.view, keys: chat.keys, mouse: { motion: false }, onSignal: async () => {
  bridge.stdin!.end()
  await closed
} })
// the clock and the spinner above the message box
setInterval(() => chat.state.busy && app.redraw(), 100).unref()
listen(chat.receive)
if (o.choose) {
  send({ do: "list" })
}
if (positionals.length) {
  chat.say(positionals.join(" "))
}
const code = await app.done()
bridge.stdin!.end()
if (chat.state.messages.length) {
  console.log(`Saved. Go on with: ix-chat --resume ${chat.state.id}`)
}
await closed
process.exit(code)
