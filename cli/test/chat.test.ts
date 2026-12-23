// The window without a terminal and without an engine.
import assert from "node:assert/strict"
import { test } from "node:test"
import { createTestApp } from "tui"
import { createChat, clean, settle } from "../src/chat.ts"

function open(columns = 80, rows = 24) {
  const jobs: any[] = []
  let time = 0
  let quit = false
  const chat = createChat({ send: (job) => jobs.push(job), quit: () => (quit = true), redraw: () => app.frame.redraw(), now: () => (time += 50) })
  const app = createTestApp({ columns, rows, view: chat.view, keys: chat.keys, mouse: { motion: false } })
  chat.receive({ on: "session", id: "a", title: "", messages: [], used: 0, room: 16384, effort: "0.9", temp: 0, cut: false })
  chat.receive({ on: "engine", state: "ready" })
  const screen = () => (app.settle(), app.screen().join("\n"))
  const write = (value: string) => {
    app.type(value)
    app.press("enter")
  }
  const answer = (value: string, kind = "answer") => chat.receive({ on: "text", kind, add: value })
  const end = (why = "stop") => chat.receive({ on: "end", why, used: 100, tokens: 50, seconds: 1 })
  return { chat, app, jobs, screen, write, answer, end, quit: () => quit }
}

test("a turn: thinking shows while it runs, folds when the answer starts, ctrl+t opens it", () => {
  const { app, jobs, screen, write, answer, end } = open()
  write("hi there")
  assert.deepEqual(jobs, [{ do: "send", text: "hi there" }])
  answer("let me see", "thinking")
  assert.match(screen(), /› hi there/)
  assert.match(screen(), /let me see/)
  answer("It is **bold**.")
  assert.doesNotMatch(screen(), /let me see/)
  assert.match(screen(), /It is bold\./)
  end()
  assert.match(screen(), /50 tokens, 50 tokens\/s/)
  app.press("ctrl+t")
  assert.match(screen(), /let me see/)
})

test("text that arrives in pieces ends up as text that arrives at once", () => {
  const source = "# Title\n\nSome `code` and **bold**, *it*.\n\n| a | b |\n|---|:-:|\n| 1 | 2 |\n\n```py\nx = 1 * 2\n```\n\n- one\n- two 日本 😀\n"
  const all = open()
  const bit = open()
  all.write("q")
  bit.write("q")
  all.answer(source)
  for (const c of source) {
    bit.answer(c)
    const now = bit.screen()
    assert.doesNotMatch(now, /\*\*|\|--|``/, now)
  }
  all.end()
  bit.end()
  assert.equal(bit.screen(), all.screen())
})

test("esc stops once, what was waiting comes back to the message box", () => {
  const { app, jobs, screen, write, answer, end } = open()
  write("one")
  answer("abc")
  write("two")
  assert.match(screen(), /1 waiting/)
  app.press("escape")
  app.press("escape")
  assert.deepEqual(jobs.map((j) => j.do), ["send", "stop"])
  end("stopped")
  assert.match(screen(), /Stopped/)
  assert.match(screen(), /› two/)
})

test("a waiting message is sent when the answer ends", () => {
  const { jobs, write, answer, end } = open()
  write("one")
  answer("abc")
  write("two")
  end()
  assert.deepEqual(jobs, [{ do: "send", text: "one" }, { do: "send", text: "two" }])
})

test("ctrl+c stops, clears, then quits", () => {
  const { app, jobs, screen, write, answer, end, quit } = open()
  write("one")
  answer("abc")
  app.press("ctrl+c")
  assert.equal(jobs.at(-1).do, "stop")
  end("stopped")
  app.type("draft")
  app.press("ctrl+c")
  assert.doesNotMatch(screen(), /draft/)
  app.press("ctrl+c")
  assert.match(screen(), /again quits/)
  assert.equal(quit(), false)
  app.press("ctrl+c")
  assert.equal(quit(), true)
})

test("scrolling up holds the place while text arrives and after a resize", () => {
  const { app, screen, write, answer } = open()
  write("one")
  answer(Array.from({ length: 80 }, (_, i) => `line${i} ${"word ".repeat(20)}\n\n`).join(""))
  screen()
  app.press("pageup")
  app.press("pageup")
  const before = /line\d+/.exec(screen())![0]
  assert.match(screen(), /more below/)
  answer("more\n\n".repeat(10))
  assert.equal(/line\d+/.exec(screen())![0], before)
  app.resize(60, 24)
  assert.ok(Math.abs(Number(/line(\d+)/.exec(screen())![1]) - Number(before.slice(4))) <= 1)
})

test("a paste keeps its lines and does not send, shift+enter starts a line", () => {
  const { app, jobs, screen } = open()
  app.input("\x1b[200~first\nsecond\x1b[201~")
  assert.equal(jobs.length, 0)
  assert.match(screen(), /› first\n\s+second/)
  app.press("enter")
  assert.equal(jobs[0].text, "first\nsecond")
})

test("commands: the menu completes, up recalls, the picker opens a chat", () => {
  const { chat, app, jobs, screen, write, end } = open()
  app.type("/res")
  assert.match(screen(), /open an old chat/)
  app.press("enter")
  assert.deepEqual(jobs.at(-1), { do: "list" })
  chat.receive({ on: "list", sessions: [{ id: "x", title: "about cats", folder: "/", used: 5, at: 0 }, { id: "y", title: "about dogs", folder: "/", used: 5, at: 0 }] })
  assert.match(screen(), /about cats/)
  app.type("dog")
  assert.doesNotMatch(screen(), /about cats/)
  app.press("enter")
  assert.deepEqual(jobs.at(-1), { do: "open", id: "y" })
  const session = { on: "session", id: "y", title: "about dogs", messages: [], used: 0, room: 16384, effort: "0.9", temp: 0, cut: false }
  chat.receive(session)
  write("/temp 0.7")
  assert.deepEqual(jobs.at(-1), { do: "set", temp: 0.7 })
  chat.receive({ ...session, temp: 0.7 })
  write("/temp hot")
  assert.match(screen(), /takes a number/)
  write("recall me")
  end()
  app.press("up")
  assert.match(screen(), /› recall me\n/)
  app.press("ctrl+c")
  write("/nonsense")
  assert.match(screen(), /There is no command/)
})

test("when the engine dies the message is kept and quitting still works", () => {
  const { chat, app, jobs, screen, write, quit } = open()
  write("one")
  chat.receive({ on: "error", fatal: true, text: "out of memory" })
  assert.match(screen(), /has stopped.*out of memory/)
  write("two")
  assert.equal(jobs.length, 1)
  assert.match(screen(), /› two/)
  app.press("ctrl+c")
  write("/quit")
  assert.equal(quit(), true)
})

test("a message written before the chat is open, or right after /new, is not lost", () => {
  const { chat, jobs, screen, write, end } = open()
  const session = { on: "session", id: "b", title: "", messages: [], used: 0, room: 16384, effort: "0.9", temp: 0, cut: false }
  write("/new")
  write("early")
  assert.deepEqual(jobs.map((j) => j.do), ["new"])
  chat.receive(session)
  assert.deepEqual(jobs.map((j) => j.do), ["new", "send"])
  assert.match(screen(), /› early/)
  end()
  write("/new")
  write("kept")
  chat.receive({ on: "error", text: "no" })
  assert.match(screen(), /› kept/)
  assert.equal(chat.state.busy, false)
})

test("control codes in an answer do not reach the terminal", () => {
  assert.equal(clean("a\x1b[31mb\tc\r\nd"), "a\ufffd[31mb  c\nd")
})

test("the debug view shows raw text and tokens, also in small windows", () => {
  for (const [columns, rows] of [[120, 30], [80, 24], [30, 10], [12, 6]] as const) {
    const { chat, app, screen, write, answer } = open(columns, rows)
    write("/debug")
    write("q")
    chat.receive({ on: "raw", ids: [123, 456] })
    answer("**raw**")
    const now = screen()
    if (rows > 20) {
      assert.match(now, /123 456/)
    }
    if (columns === 120) {
      assert.match(now, /\*\*raw\*\*/)
    }
    app.press("ctrl+g")
    assert.doesNotMatch(screen(), /123 456/)
  }
})

test("a long chat draws fast", () => {
  const { chat, screen, answer } = open(120, 50)
  const messages = Array.from({ length: 400 }, (_, i) => ({ who: i % 2 ? "model" : "you", kind: "answer", text: `**${i}** ${"some words and `code` ".repeat(40)}`, whole: true }))
  chat.receive({ on: "session", id: "a", title: "", messages, used: 0, room: 16384, effort: "0.9", temp: 0, cut: false })
  screen()
  const long = "A paragraph with some **bold** text in it.\n\n".repeat(300)
  answer(long)
  const times: number[] = []
  for (let i = 0; i < 50; i++) {
    answer("word ")
    screen()
    times.push(chat.debug.last)
  }
  times.sort((a, b) => a - b)
  console.log(`view: middle ${times[25]!.toFixed(1)} ms, most ${times.at(-1)!.toFixed(1)} ms`)
  assert.ok(times[25]! < 16)
})

test("settle never loses text except a table that has just begun", () => {
  assert.equal(settle("a **b"), "a **b**")
  assert.equal(settle("a `"), "a ")
  assert.equal(settle("x\n| a | b |\n|--"), "x")
  assert.equal(settle("```\n**a"), "```\n**a")
})
