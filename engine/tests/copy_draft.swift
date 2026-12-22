// Copy guesses start only from text the model wrote. Needs no GPU and no weights:
//   swiftc -O -parse-as-library Draft.swift tests/copy_draft.swift -o /tmp/copy_draft && /tmp/copy_draft   (in engine/)
enum KVLayout { static let draft = 29 }

@main struct Test {
    static func draft(_ prompt: [Int], _ answer: [Int]) -> CopyDraft {
        var d = CopyDraft()
        for id in prompt { d.append(id) }
        d.prompt = prompt.count
        for id in answer { d.append(id) }
        return d
    }
    static func main() {
        let header = Array(100..<130)
        // Two chat turns end in the same 30-token header and the answers start alike. The match is long, yet no guess.
        let chat = header + [1, 2, 3, 4, 5, 6, 7, 8, 9] + header
        let first = draft(chat, [1])
        precondition(first.match == 31 && first.guesses(limit: 28).isEmpty)
        // The model quotes its prompt: 7 written tokens are too few, 8 give 3 guesses, 16 give 7.
        let source = Array(1000..<1100)
        precondition(draft(source + [5], Array(source[20..<27])).guesses(limit: 28).isEmpty)
        precondition(draft(source + [5], Array(source[20..<28])).guesses(limit: 28) == Array(source[28..<31]))
        precondition(draft(source + [5], Array(source[20..<36])).guesses(limit: 28) == Array(source[36..<43]))
        // A long repeat still gets full steps, and the limit still holds.
        let long = draft(source + [5], Array(source[10..<60]))
        precondition(long.guesses(limit: 28) == Array(source[60..<88]) && long.guesses(limit: 2).count == 2)
        print("copy_draft: ok")
    }
}
