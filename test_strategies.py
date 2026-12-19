from strategies import single_line, zones_original, zones_fixed

H, FPS = 100, 10  # door line 40, room line 50, single line 45


def frames(tid, ys, cls=0):
    return [[(tid, cls, y)] for y in ys]


def test_turn_back_fools_single_line_and_original_but_not_fixed():
    tr = frames(1, [20, 47, 20])  # steps into the doorway past the middle, then turns back
    assert single_line(tr, H, FPS) == (1, 1)
    assert zones_original(tr, H, FPS) == (0, 1)
    assert zones_fixed(tr, H, FPS) == (0, 0)


def test_clean_entry_counted_by_all():
    tr = frames(1, [20, 45, 70])
    for fn in (single_line, zones_original, zones_fixed):
        assert fn(tr, H, FPS) == (1, 0)


def test_ball_is_dropped_by_people_filter():
    tr = frames(7, [20, 45, 70], cls=32)  # COCO 32 = sports ball
    people = [[r for r in f if r[1] == 0] for f in tr]
    assert zones_fixed(people, H, FPS) == (0, 0)
    assert single_line(tr, H, FPS) == (1, 0)  # a generic counter counts the ball
