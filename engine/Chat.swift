// A chat that stays open: each turn runs only its new tokens. Protocol and design: packets/D-CHAT-KEEP.md.
import Foundation

func chat(model: String, library: String, room: Int, stop: Int, chunk: Int, drafting: Bool, sampling: Sampling?) {
    let engine = Engine(model: model, library: library, cap: room, chunk: max(chunk, KVLayout.draft), sampling: sampling)
    if drafting { addDrafter(to: engine, library: library) }
    let writer = Writer(engine, chunk: min(chunk, engine.chunk), drafting: drafting, stop: stop)
    enum State { case open, cut, full }  // open: takes a turn. cut: the answer is not finished
    var state = State.open
    func say(_ line: String) { FileHandle.standardOutput.write(Data((line + "\n").utf8)) }
    func now() -> Double { ProcessInfo.processInfo.systemUptime }

    func answer(_ new: [Int], _ count: Int) {
        let used = writer.text.tokens.count, most = min(count, room - used - new.count)
        let t0 = now()
        writer.read(new)
        let t1 = now()
        let end = writer.write(most) { ids in say("+ " + ids.map(String.init).joined(separator: " ")) }
        let all = writer.text.tokens.count
        FileHandle.standardError.write(Data(writer.timing(prompt: new.count + min(used, 1), reading: t1 - t0,
                                                          written: all - used - new.count, writing: now() - t1).utf8))
        if all == room { state = .full } else { state = end == .stop ? .open : .cut }
        say("done \(state == .full ? "room" : end.rawValue) \(all)")
    }

    FileHandle.standardError.write(Data("room for \(room) tokens, prompts \(writer.chunk) at a time\n".utf8))
    say("ready \(room)")
    while let line = readLine() {
        let words = line.split(whereSeparator: \.isWhitespace), numbers = words.dropFirst().map { Int($0) ?? -1 }
        let used = writer.text.tokens.count
        switch words.first {
        case "reset" where numbers.isEmpty || (sampling != nil && numbers.count == 1 && UInt32(exactly: numbers[0]) != nil):
            if let seed = numbers.first { engine.sampling?.seed = UInt32(seed) }  // otherwise the same questions get the same answers
            writer.reset()
            state = .open
            say("ready \(room)")
        case "more" where numbers.count == 1 && numbers[0] > 0:
            if state == .cut { answer([], numbers[0]) } else { say("error no answer was cut") }
        case "turn" where numbers.count > 1 && numbers[0] > 0 && numbers.dropFirst().allSatisfy({ (0..<VOCAB).contains($0) }):
            if state == .cut { say("error the last answer was cut: more or reset") }
            else if used + numbers.count > room || state == .full { say("error no room: \(used) of \(room) tokens used") }
            else { answer(Array(numbers.dropFirst()), numbers[0]) }
        default: say("error expected: turn COUNT ID..., more COUNT, or reset\(sampling == nil ? "" : " [SEED]")")
        }
    }
}
