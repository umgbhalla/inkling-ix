"""CPU controls. The wrong cursor lies about neither token count nor status."""
import io
import unittest

from cases import COUNT, ENGINE_DATA, cases, read
from check import parse_ids, receive, script, settings, validate_answer, verify


def continuation(prefix):
    # Every prefix length produces a distinct first pick in this test.
    return tuple(range(len(prefix), len(prefix) + COUNT))


class Session:
    """Respond by indexing the actual history sent by the test client."""

    def __init__(self, case, room, shift):
        self.case = case
        self.room = room
        self.shift = shift
        self.history = ()
        self.status = "ready"

    def exchange(self, command):
        if command is None or command == "reset":
            self.history = ()
            self.status = "ready"
            return self.status, self.room, ()
        op, count, *ids = command.split()
        count = int(count)
        if op == "more" and self.status != "count":
            return "error", None, ()
        if op == "turn" and self.status not in ("ready", "stop"):
            return "error", None, ()
        if self.status == "stop":
            # Damage only the hidden cursor. All protocol counts remain correct.
            prefix = self.history[:-1] if self.shift < 0 else self.history + self.history[-1:] * self.shift
            new = parse_ids(ids)
            self.history += new
            out = continuation(prefix + new)
        elif op == "more":
            out = self.case.answer[len(self.history) - len(self.case.prompt):]
        else:
            self.history = parse_ids(ids)
            if self.history == self.case.prompt and count != 4:
                out = self.case.answer
            else:
                out = read(ENGINE_DATA / "short.instruct.expected")[:4]
        out = out[:count]
        self.history += out
        self.status = "stop" if out[-1] == self.case.stop else "count"
        if len(self.history) == self.room:
            self.status = "room"
        return self.status, len(self.history), out


class ChatCheck(unittest.TestCase):
    def test_boundaries(self):
        prompts = cases()
        for p, w in ((31, 29), (32, 30), (1279, 127), (1280, 128),
                     (4095, 255), (4096, 256), (8191, 257), (8192, 257)):
            case = prompts[f"p{p}"]
            self.assertEqual(case.cursor, p)
            self.assertEqual(len(case.reread) - p, w)
            self.assertEqual(case.reread[p], case.stop)
        for case in prompts.values():
            self.assertEqual(case.answer.count(case.stop), 1)
            self.assertEqual(case.reread, case.prompt + case.answer + case.question)

    def test_correct_and_wrong_cursor(self):
        for case in cases().values():
            for room in (len(case.reread) + COUNT, 16384):
                gold = continuation(case.reread)
                with self.subTest(case=case.name, room=room):
                    verify(case, gold, room, Session(case, room, 0).exchange)
                    for shift in (-1, 1):
                        with self.assertRaisesRegex(ValueError, "ID at offset 0"):
                            verify(case, gold, room, Session(case, room, shift).exchange)

    def test_stop_on_last_slot(self):
        case = cases()["eos"]
        gold = continuation(case.reread)[:-1] + (case.stop,)
        room = len(case.reread) + COUNT
        for capacity, reason in ((room, "room"), (room + 1, "stop")):
            commands = list(script(case, gold, capacity))
            self.assertEqual(commands[4][1:], (reason, room, gold))

    def test_stream(self):
        stream = io.StringIO("+ 7 8\n+ 9\ndone stop 40\nready 50\n")
        self.assertEqual(receive(stream), ("stop", 40, (7, 8, 9)))
        self.assertEqual(receive(stream), ("ready", 50, ()))
        for bad in ("+\n", "+ 1\n", "done maybe 1\n", "+ -2\n", "+ 200058\n", "done room -\n"):
            with self.assertRaises(ValueError):
                receive(io.StringIO(bad))

    def test_reference_stop(self):
        case = cases()["eos"]
        validate_answer(case, (1, case.stop))
        for bad in ((), (1,), (case.stop, 1), (1,) * (COUNT + 1)):
            with self.assertRaises(ValueError):
                validate_answer(case, bad)

    def test_draft_settings(self):
        self.assertEqual(settings("plain")["IX_DRAFT"], "0")
        self.assertNotIn("IX_DRAFTER", settings("copy"))
        with self.assertRaises(ValueError):
            settings("redhat")


if __name__ == "__main__":
    unittest.main()
