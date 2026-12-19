from counting import ZoneCounter

H = 100  # frame height; door line at 40, room line at 50


def walk(c, tid, ys, t0=0.0, dt=0.1):
    return [c.update(tid, y, H, t0 + i * dt) for i, y in enumerate(ys)]


def test_entry_and_exit():
    c = ZoneCounter()
    assert "ENTRY" in walk(c, 1, [20, 45, 70])
    assert "EXIT" in walk(c, 1, [70, 45, 20], t0=10)
    assert (c.entered, c.exited) == (1, 1)


def test_lingering_in_doorway_is_not_counted():
    c = ZoneCounter()
    walk(c, 1, [20, 42, 48, 41, 47, 44, 20])  # steps into the doorway, then leaves the way they came
    assert (c.entered, c.exited) == (0, 0)


def test_passerby_who_stays_outside_is_not_counted():
    c = ZoneCounter()
    walk(c, 1, [10, 25, 30, 15, 5])
    assert (c.entered, c.exited) == (0, 0)


def test_jitter_across_line_counts_once():
    c = ZoneCounter()
    walk(c, 1, [20, 55, 49, 55, 49, 55], dt=0.2)  # bounces on the room line within the cooldown
    assert c.entered == 1


def test_two_people_counted_separately():
    c = ZoneCounter()
    walk(c, 1, [20, 70])
    walk(c, 2, [20, 70])
    assert c.entered == 2


def test_first_sighting_inside_is_not_an_entry():
    c = ZoneCounter()
    walk(c, 1, [80, 85, 90])
    assert c.entered == 0


def test_stepping_into_doorway_from_inside_and_back_is_not_counted():
    c = ZoneCounter()
    walk(c, 1, [80, 45, 42, 75, 80])
    assert (c.entered, c.exited) == (0, 0)


def test_first_seen_in_doorway_then_inside_counts_one_entry():
    c = ZoneCounter()
    walk(c, 1, [45, 60, 45, 60], dt=2)  # later doorway visits from inside don't count again
    assert (c.entered, c.exited) == (1, 0)
