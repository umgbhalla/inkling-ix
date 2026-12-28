"""Verify the planner pairing and exact reduction indexing with no GPU."""


def paired(users):
    wide = users // 16 + (users % 16 > 8)
    covered = []
    for k in range(0, users, 16):
        count = min(16, users - k)
        if k // 16 < wide:
            if k % 32 == 16:
                count = 0
            elif users - k > 24:
                count = min(32, users - k)
        for u in range(count):
            j, inner = divmod(u, 8)
            tile = k // 16 + j // 2
            assert tile < wide or k // 16 >= wide
            covered.append(tile * 16 + (j % 2) * 8 + inner)
    assert covered == list(range(users))


def grid(rows, users, chains, block=8):
    assert 8 * rows * users * 32 * 8 <= 32768
    assert 2304 % (rows * 8) == 0
    positions = set()
    for sg in range(8 // chains):
        for m in range(sg, rows * users, 8 // chains):
            i, j = divmod(m, users)
            for lane in range(32):
                r = lane % 8 // 2 + lane // 16 * 4
                k = lane % 2 * 2 + lane // 8 % 2 * 4
                for h in (0, 1):
                    out = i * 8 + r, j * 8 + k + h
                    assert out not in positions
                    positions.add(out)
    assert positions == {(r, u) for r in range(rows * 8) for u in range(users * 8)}
    for cols in (1152, 2304):
        groups = []
        for sg in range(8 // chains):
            for d in range(chains):
                chain = []
                for b in range(sg * chains * block, cols, 8 * block):
                    for c in range(b, b + block, 8):
                        column = c + d * block
                        assert column // (2 * block) == c // (2 * block)
                        chain.append(column)
                groups.append(chain)
        reference = [[b + offset for b in range(p*block, cols, 8*block)
                      for offset in range(0, block, 8)] for p in range(8)]
        assert groups == reference


def attention_join():
    # Symbolic sums preserve both operand order and parentheses.
    parts = list(range(8))
    for distance in (4, 2, 1):
        parts = [(parts[i], parts[i + distance]) for i in range(distance)]
    slots = [(i, i+4) for i in range(4)]
    assert parts[0] == ((slots[0], slots[2]), (slots[1], slots[3]))
    for valid in range(1, 9):
        writes, representatives = [], []
        for lane in range(32):
            row = (lane & 7) // 2 + (4 if lane & 16 else 0)
            col = 2 * ((2 if lane & 8 else 0) + (lane & 1))
            if lane == 2 * (row & 3) + (16 if row & 4 else 0):
                representatives.append(row)
            if row < valid:
                for sg in range(8):
                    for ct in (sg, sg+8):
                        writes.extend([(row, ct*8 + col), (row, ct*8 + col+1)])
        assert sorted(representatives) == list(range(8))
        assert sorted(writes) == [(r, c) for r in range(valid) for c in range(128)]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    for total in range(257):
        paired(total)
    for shape in [(4, 2, 1), (8, 2, 1), (4, 4, 1), (4, 2, 2)]:
        grid(*shape)
    grid(4, 1, 1)
    grid(4, 1, 2)
    grid(4, 2, 2, block=16)
    for users in [1, 2]:
        grid(4, users, 1, block=16)
    attention_join()
    print("[M] All 257 populations map each user once. All row and chain layouts match.")
