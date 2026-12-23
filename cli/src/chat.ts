// The chat window: state, what is drawn, what keys do. It knows nothing about processes, so tests run it with a fake engine.
import {
  createInputHistory,
  createMarkdown,
  drawLines,
  type Frame,
  type Key,
  type Line,
  matchesShortcut,
  type Rect,
  ScrollArea,
  Textarea,
  text,
  truncate,
  widthOf,
  wrap,
} from "tui"

export interface Message {
  who: "you" | "model"
  kind: string
  text: string
  whole: boolean
}
interface Saved {
  id: string
  title: string
  folder: string | null
  used: number
  at: number
}
// What bridge.py says. The list is at the top of that file.
export type Event = { on: string; [key: string]: any }
export interface Backend {
  send(job: Record<string, unknown>): void
  quit(): void
  redraw(): void
  now(): number
}

const COMMANDS: [name: string, help: string][] = [
  ["/new", "start another chat"],
  ["/resume", "open an old chat"],
  ["/more", "go on with an answer that was cut or stopped"],
  ["/retry", "another answer to the last message (needs a temperature)"],
  ["/undo", "take back the last message and edit it"],
  ["/copy", "copy the last answer"],
  ["/think", "show or fold the thinking (ctrl+t)"],
  ["/effort", "how much it thinks, 0 to 0.99, from the next chat on"],
  ["/temp", "0 picks the likeliest token, 1 draws from the model's own odds"],
  ["/debug", "raw text, tokens and drawing times (ctrl+g)"],
  ["/mouse", "give the mouse back to the terminal, to select text"],
  ["/help", "keys and commands"],
  ["/quit", "end. The chat is saved"],
]
const HELP = [
  "enter sends · ctrl+j or shift+enter starts a new line · esc stops an answer",
  "ctrl+c stops, clears, then quits · page up and page down scroll · up and down recall messages",
  "",
  ...COMMANDS.map(([name, help]) => `${name.padEnd(9)} ${help}`),
].join("\n")
const SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

/** Terminal control codes in a text must never reach the terminal. */
export const clean = (s: string) =>
  s.replace(/\r\n?/g, "\n").replace(/\t/g, "  ").replace(/[\u0000-\u0009\u000b-\u001f\u007f-\u009f]/g, "\ufffd")

const number = (n: number) => String(Math.round(n)).replace(/\B(?=(\d{3})+$)/g, ",")

export function createChat(backend: Backend, options: { debug?: boolean } = {}) {
  const state = {
    draft: "",
    engine: "loading",
    id: "",
    title: "",
    messages: [] as Message[],
    used: 0,
    room: 0,
    effort: "",
    temp: 0,
    cut: false,
    waiting: true, // for the bridge to say which chat is open: messages are held back until then
    busy: false,
    stopping: false,
    queued: [] as string[],
    note: "",
    thinking: false, // whether finished thinking is unfolded
    debug: options.debug ?? false,
    mouse: true,
    picking: null as Saved[] | null,
    chosen: 0,
    armed: false, // the next ctrl+c quits
    began: 0,
    first: 0,
    written: 0,
    reading: 0,
    kept: 0,
    speed: "",
    help: false,
  }
  const debug = { ids: [] as number[], engine: "", draws: 0, last: 0, worst: 0, laid: 0, reused: 0, rows: 0, offset: 0 }

  // Rows of each message, kept until its text, the width or the folding changes
  let rowsOf = new WeakMap<Message, { key: string; lines: Line[] }>()
  let settled: ReturnType<typeof createMarkdown> | null = null
  let live: ReturnType<typeof createMarkdown> | null = null // its own, since every new piece of text would stay in the cache
  let liveUses = 0
  let top = { message: 0, row: 0, shape: "" } // what the reader looks at, to find it again after a resize
  let input: { setValue(value: string): void } | null = null
  let scroll: { scroll(key: Key): boolean; scrollToEnd(): void } | null = null
  let copy: string | null = null

  const history = createInputHistory({
    entries: () => state.messages.filter((m) => m.who === "you").map((m) => m.text),
    read: () => state.draft,
    write: (next) => {
      put(next)
      return true
    },
  })

  function put(value: string) {
    state.draft = value
    input?.setValue(value)
  }

  function ask(job: Record<string, unknown>) {
    state.note = ""
    state.busy = true
    state.stopping = false
    state.began = backend.now()
    state.first = 0
    state.written = 0
    backend.send(job)
  }

  function stop() {
    if (!state.stopping) {
      state.stopping = true
      backend.send({ do: "stop" })
    }
    if (state.queued.length) {
      put([...state.queued, state.draft].filter(Boolean).join("\n"))
      state.queued = []
    }
  }

  function say(message: string) {
    if (state.engine === "stopped") {
      put(message)
      return
    }
    if (state.busy || state.waiting) {
      state.queued.push(message)
      return
    }
    state.messages.push({ who: "you", kind: "answer", text: message, whole: true })
    state.cut = false
    state.title ||= message.split(/\s+/).join(" ").trim().slice(0, 80)
    ask({ do: "send", text: message })
    scroll?.scrollToEnd()
  }

  function change(job: Record<string, unknown>) {
    state.waiting = true
    backend.send(job)
  }

  function next() {
    const message = state.queued.shift()
    if (message !== undefined) {
      say(message)
    }
  }

  function pick(saved: Saved | undefined) {
    state.picking = null
    if (saved) {
      change({ do: "open", id: saved.id })
    }
  }

  const found = () =>
    (state.picking ?? []).filter((s) => `${s.title} ${s.id} ${s.folder}`.toLowerCase().includes(state.draft.trim().toLowerCase()))
  const matching = () => (/^\/\w*$/.test(state.draft) && !state.picking ? COMMANDS.filter(([name]) => name.startsWith(state.draft)) : [])

  function command(line: string) {
    const [name, value] = line.trim().split(/\s+/, 2)
    const idle = !state.busy
    state.note = ""
    if (name === "/quit" || name === "/exit") {
      backend.quit()
    } else if (name === "/help") {
      state.help = !state.help
    } else if (name === "/think") {
      state.thinking = !state.thinking
    } else if (name === "/debug") {
      state.debug = !state.debug
    } else if (name === "/mouse") {
      state.mouse = !state.mouse
      state.note = state.mouse ? "The wheel scrolls the chat again." : "The terminal has the mouse: select text as usual. /mouse switches back."
    } else if (name === "/copy") {
      copy = state.messages.findLast((m) => m.who === "model" && m.kind === "answer")?.text ?? null
      state.note = copy ? "Copied the last answer." : "There is no answer yet."
    } else if (state.engine === "stopped") {
      state.note = ""
    } else if (!idle) {
      state.note = "Stop the answer first: esc."
    } else if (name === "/new" || name === "/clear") {
      change({ do: "new" })
    } else if (name === "/resume") {
      backend.send({ do: "list" })
    } else if (name === "/undo") {
      change({ do: "undo" })
    } else if (name === "/more" || name === "/retry") {
      ask({ do: name.slice(1) })
    } else if (name === "/effort" || name === "/temp") {
      const x = Number(value)
      const top = name === "/temp" ? 100 : 0.99
      if (value === undefined || !(x >= 0 && x <= top) || (name === "/temp" && x > 0 && x < 0.01)) {
        state.note = `${name} takes a number from 0 to ${top}. Now: ${name === "/temp" ? state.temp : state.effort}`
      } else {
        change(name === "/temp" ? { do: "set", temp: x } : { do: "set", effort: String(x) })
        state.note = name === "/effort" && state.messages.length ? "Counts from the next chat on: /new" : ""
      }
    } else {
      state.note = `There is no command ${name}. /help lists them.`
    }
  }

  function submit(value: string) {
    state.armed = false
    history.reset()
    if (state.picking) {
      pick(found()[state.chosen])
      put("")
      return
    }
    const menu = matching()
    if (menu.length) {
      value = menu.some(([name]) => name === value) ? value : (menu[Math.min(state.chosen, menu.length - 1)] ?? menu[0]!)[0]
    }
    if (!value.trim()) {
      return
    }
    put("")
    state.chosen = 0
    if (/^\/\w+(\s|$)/.test(value)) {
      command(value)
    } else {
      state.help = false
      say(value)
    }
  }

  function receive(e: Event) {
    if (e.on === "engine") {
      state.engine = e.state
    } else if (e.on === "session") {
      Object.assign(state, { id: e.id, title: e.title, used: e.used, room: e.room, effort: e.effort, temp: e.temp, cut: e.cut, messages: e.messages })
      live = null
      scroll?.scrollToEnd()
      state.waiting = false
      if (!state.busy) {
        next()
      }
    } else if (e.on === "begin") {
      Object.assign(state, { reading: e.reading, kept: e.kept })
    } else if (e.on === "text") {
      state.first ||= backend.now()
      const last = state.messages.at(-1)
      if (last?.who === "model" && last.kind === e.kind && !last.whole) {
        last.text += e.add
      } else {
        if (last) {
          last.whole = true
        }
        state.messages.push({ who: "model", kind: e.kind, text: e.add, whole: false })
        live = null
      }
    } else if (e.on === "raw") {
      if (e.ids) {
        state.first ||= backend.now()
        state.written += e.ids.length
        state.used += e.ids.length
        debug.ids = [...debug.ids, ...e.ids].slice(-60)
      }
      debug.engine = e.engine ?? debug.engine
    } else if (e.on === "end") {
      const last = state.messages.at(-1)
      if (last) {
        last.whole = true
      }
      live = null
      Object.assign(state, { busy: false, stopping: false, used: e.used, cut: e.why !== "stop" })
      state.speed = e.seconds > 0.2 ? `${number(e.tokens)} tokens, ${number(e.tokens / e.seconds)} tokens/s` : ""
      state.note = { stopped: "Stopped. /more goes on, or just write.", count: "The answer is long. /more goes on, or just write.", room: "This chat is full. /new starts another one." }[e.why as string] ?? ""
      next()
    } else if (e.on === "list") {
      state.picking = e.sessions
      state.chosen = 0
    } else if (e.on === "undone") {
      put(e.text)
    } else if (e.on === "error") {
      state.note = e.text
      state.busy = state.stopping = state.waiting = false
      if (state.queued.length) {
        put([...state.queued, state.draft].filter(Boolean).join("\n"))
        state.queued = []
      }
      if (e.fatal) {
        state.engine = "stopped"
      }
    }
    backend.redraw()
  }

  function keys(key: Key): boolean {
    const armed = state.armed
    state.armed = false
    if (matchesShortcut(key, "ctrl+c")) {
      if (state.picking) {
        state.picking = null
        put("")
      } else if (state.busy) {
        stop()
      } else if (state.draft) {
        put("")
      } else if (armed) {
        backend.quit()
      } else {
        state.armed = true
      }
      return true
    }
    if (matchesShortcut(key, "ctrl+d") && !state.draft && !state.busy) {
      backend.quit()
      return true
    }
    if (key.name === "escape") {
      if (state.picking) {
        state.picking = null
        put("")
      } else if (state.busy) {
        stop()
      } else {
        state.note = ""
        state.help = false
      }
      return true
    }
    if (matchesShortcut(key, "ctrl+t")) {
      state.thinking = !state.thinking
      return true
    }
    if (matchesShortcut(key, "ctrl+g")) {
      state.debug = !state.debug
      return true
    }
    const choices = state.picking ? found().length : matching().length
    if (choices && (key.name === "up" || key.name === "down")) {
      state.chosen = (Math.min(state.chosen, choices - 1) + (key.name === "up" ? choices - 1 : 1)) % choices
      return true
    }
    if (key.name === "pageup" || key.name === "pagedown") {
      return scroll?.scroll(key) ?? false
    }
    return history.keys(key)
  }

  // Drawing

  function lay(frame: Frame, m: Message, columns: number): Line[] {
    const open = state.thinking || !m.whole
    const key = `${columns} ${frame.styles.generation()} ${open} ${m.whole} ${m.text.length}`
    const old = rowsOf.get(m)
    if (old?.key === key) {
      debug.reused++
      return old.lines
    }
    debug.laid++
    const dim = frame.styles.style(frame.theme.muted)
    const body = clean(m.text).trim()
    let lines: Line[]
    if (m.who === "you") {
      const bold = frame.styles.style({ bold: true })
      const mark = frame.styles.style(frame.theme.primary)
      lines = wrap(body, columns - 2).map((row, k) => [{ text: k ? "  " : "› ", style: mark }, { text: row, style: bold }])
    } else if (m.kind === "thinking") {
      lines = [[{ text: open ? "▾ thinking" : "▸ thinking (ctrl+t shows it)", style: dim }]]
      if (open) {
        lines.push(...wrap(body, columns - 2).map((row): Line => [{ text: `  ${row}`, style: dim }]))
      }
    } else if (m.whole) {
      settled ??= createMarkdown(frame.styles, frame.theme)
      lines = settled.lines(body, columns)
    } else {
      if (!live || ++liveUses > 200) {
        live = createMarkdown(frame.styles, frame.theme)
        liveUses = 0
      }
      lines = live.lines(settle(body), columns)
    }
    lines = [...lines, []]
    rowsOf.set(m, { key, lines })
    return lines
  }

  function transcript(frame: Frame, rect: Rect) {
    const columns = Math.max(10, rect.columns - 1) // the last column is the scroll bar's
    const blocks = state.messages.map((m) => lay(frame, m, columns))
    const starts: number[] = []
    let total = 0
    for (const block of blocks) {
      starts.push(total)
      total += block.length
    }
    ScrollArea.Root(frame, { id: "chat", label: "Chat", total, stickToEnd: true, focusable: false }, (area) => {
      scroll = area.api
      const shape = `${columns} ${state.thinking}`
      if (top.shape && top.shape !== shape && !area.api.isAtEnd() && blocks[top.message]) {
        area.api.scrollTo(starts[top.message]! + Math.min(top.row, blocks[top.message]!.length - 1))
      }
      ScrollArea.Viewport(area, rect, (view) => {
        const offset = view.api.offset()
        const first = Math.max(0, starts.findLastIndex((s) => s <= offset))
        top = { message: first, row: offset - (starts[first] ?? 0), shape }
        debug.rows = total
        debug.offset = offset
        for (let k = first; k < blocks.length && starts[k]! < offset + view.rect.rows; k++) {
          const from = Math.max(0, offset - starts[k]!)
          const y = view.rect.y + Math.max(0, starts[k]! - offset)
          drawLines(frame, { ...view.rect, y, rows: view.rect.y + view.rect.rows - y }, blocks[k]!, from)
        }
      })
      if (!area.api.isAtEnd()) {
        const hint = " more below: page down "
        text(frame, rect.x + rect.columns - 2 - hint.length, rect.y + rect.rows - 1, hint, { inverse: true })
      }
    })
  }

  function inspector(frame: Frame, rect: Rect) {
    const muted = frame.theme.muted
    const last = state.messages.at(-1)
    const rows = [
      `engine   ${state.engine}, ${state.busy ? (state.stopping ? "stopping" : "writing") : "waiting"}`,
      `read     ${number(state.reading)} new, ${number(state.kept)} kept from before`,
      `draw     ${debug.last.toFixed(1)} ms, most ${debug.worst.toFixed(1)}, ${debug.draws} times`,
      `layout   ${debug.laid} laid out, ${debug.reused} reused`,
      `scroll   row ${debug.offset} of ${debug.rows}`,
      ...wrap(`said     ${debug.engine}`, rect.columns - 2),
      "",
      "last tokens",
      ...wrap(debug.ids.join(" "), rect.columns - 2).slice(-4),
      "",
      `raw text (${last?.kind ?? "none"})`,
    ]
    const left = rect.rows - rows.length
    const raw = last && left > 0 ? wrap(clean(last.text).replaceAll("\n", "⏎\n"), rect.columns - 2).slice(-left) : []
    for (let y = 0; y < rect.rows; y++) {
      text(frame, rect.x, rect.y + y, "│", muted)
      text(frame, rect.x + 2, rect.y + y, rows[y] ?? raw[y - rows.length] ?? "", y < rows.length ? muted : 0, rect)
    }
  }

  function list(frame: Frame, rect: Rect, rows: [string, string][], chosen: number) {
    const from = Math.max(0, Math.min(chosen - rect.rows + 1, rows.length - rect.rows))
    const wide = Math.max(0, ...rows.map(([a]) => widthOf(a)))
    rows.slice(from, from + rect.rows).forEach(([a, b], k) => {
      const on = from + k === chosen
      const x = text(frame, rect.x, rect.y + k, `${on ? "› " : "  "}${a}`, on ? frame.theme.primary : 0, rect)
      text(frame, Math.max(x, rect.x + 2 + wide) + 2, rect.y + k, truncate(b, Math.max(0, rect.columns - wide - 4)), frame.theme.muted, rect)
    })
  }

  function status(): string {
    if (state.engine === "stopped") {
      return `The engine has stopped: ${clean(state.note).trim().split("\n").at(-1)}. The chat is saved. /quit, then ix-chat --continue`
    }
    if (state.engine === "loading") {
      return state.queued.length || state.busy ? "loading the model, your message goes first" : "loading the model, you can already write"
    }
    if (state.busy) {
      const mark = SPINNER[Math.floor(backend.now() / 100) % SPINNER.length]
      const seconds = (backend.now() - (state.first || state.began)) / 1000
      const what = state.stopping ? "stopping" : state.first ? (state.messages.at(-1)?.kind === "thinking" ? "thinking" : "writing") : `reading ${number(state.reading)} tokens`
      const speed = seconds > 0.5 && state.first ? ` · ${number(state.written / seconds)} tokens/s` : ""
      return `${mark} ${what} · ${number(seconds)} s${speed} · esc stops${state.queued.length ? ` · ${state.queued.length} waiting` : ""}`
    }
    return state.note || state.speed
  }

  function view(frame: Frame) {
    const started = performance.now()
    frame.mouse = state.mouse
    if (copy !== null) {
      frame.copy(copy)
      copy = null
    }
    const { columns, rows } = frame.rect
    const muted = frame.theme.muted
    text(frame, 1, 0, truncate(clean(state.title) || "new chat", columns - 14), frame.theme.heading)
    text(frame, columns - 11, 0, "Inkling-2", muted)
    Textarea.Root(
      frame,
      { id: "message", label: "Message", autoFocus: true, value: state.draft, onValueChange: (value) => ((state.draft = value), (state.chosen = 0), (state.armed = false)), onSubmit: submit },
      (root) => {
        input = root.api
        const high = Math.max(1, Math.min(8, Math.floor(rows / 3), root.api.rows(columns - 4)))
        const box = rows - 1 - high
        Textarea.Field(root, { x: 3, y: box, columns: columns - 4, rows: high })
        text(frame, 1, box, "›", frame.theme.primary)
        if (!state.draft) {
          text(frame, 4, box, state.picking ? "type to search" : state.messages.length ? "" : "Ask something. /help lists the commands", muted)
        }
        text(frame, 1, box - 1, truncate(status(), columns - 2), state.engine === "stopped" ? frame.theme.destructive : muted)

        const menu = matching()
        const extra = state.help ? HELP.split("\n") : []
        const above = Math.min(menu.length || extra.length, Math.max(0, box - 6))
        const area = { x: 1, y: 2, columns: columns - 2, rows: Math.max(1, box - 4 - above) }
        const lower = { x: 1, y: box - 1 - above, columns: columns - 2, rows: above }
        if (menu.length) {
          list(frame, lower, menu, Math.min(state.chosen, menu.length - 1))
        } else {
          extra.slice(0, above).forEach((line, k) => text(frame, 1, lower.y + k, line, muted))
        }
        const wide = columns >= 90
        const side = !state.debug ? 0 : wide ? Math.floor(area.columns * 0.4) : 0
        const below = state.debug && !wide ? Math.floor(area.rows / 2) : 0
        const chat = { ...area, columns: area.columns - side - (side ? 1 : 0), rows: area.rows - below }
        if (state.picking) {
          const all = found().map((s): [string, string] => [
            `${new Date(s.at * 1000).toISOString().slice(0, 10)}  ${number(s.used).padStart(6)} tokens`,
            clean(s.title),
          ])
          all.length ? list(frame, area, all, Math.min(state.chosen, all.length - 1)) : text(frame, 1, 2, "No chats found.", muted)
        } else if (state.debug) {
          inspector(frame, side ? { ...area, x: area.x + area.columns - side, columns: side } : { ...area, y: area.y + chat.rows, rows: below })
        }
        // also drawn behind the picker: a part that is missing from one frame forgets where it was
        transcript(frame, state.picking ? { ...chat, rows: 0 } : chat)
      },
    )
    const facts = [`effort ${state.effort}`, `temp ${state.temp}`, `${number(state.used)} of ${number(state.room)} tokens`].join(" · ")
    text(frame, 1, rows - 1, state.armed ? "ctrl+c again quits" : truncate(facts, columns - 2), muted)
    debug.draws++
    debug.last = performance.now() - started
    debug.worst = Math.max(debug.worst, debug.last)
  }

  return { state, debug, view, keys, receive, say }
}

/** Half an answer, with the marks on its last line closed, so that text does not jump when the closing mark arrives. */
export function settle(source: string): string {
  const fences = source.match(/^ {0,3}(```|~~~)/gm)?.length ?? 0
  const lines = source.split("\n")
  let last = lines.pop() ?? ""
  if (/^ {0,3}(`{1,2}|~{1,2})$/.test(last)) {
    return lines.join("\n") // the first half of a mark that opens or closes a code block
  }
  if (fences % 2 || /^ {0,3}(```|~~~)/.test(last)) {
    return source // code is drawn as code up to the end
  }
  // a table row or its divider that is not finished would first be drawn as a paragraph
  if (/^\s*\|/.test(last)) {
    const head = lines.at(-1) ?? ""
    if (/^\s*\|/.test(head) && !/^\s*\|/.test(lines.at(-2) ?? "")) {
      lines.pop()
    }
    return lines.join("\n")
  }
  if (/^\s*\|/.test(lines.at(-1) ?? "") && !/^\s*\|/.test(lines.at(-2) ?? "") && last === "") {
    lines.pop()
    return lines.join("\n")
  }
  if ((last.match(/`/g)?.length ?? 0) % 2) {
    last = last.endsWith("`") ? last.slice(0, -1) : `${last}\``
  } else if ((last.match(/\*\*/g)?.length ?? 0) % 2) {
    last = last.endsWith("**") ? last.slice(0, -2) : `${last.replace(/\*$/, "")}**`
  }
  return [...lines, last].join("\n")
}
