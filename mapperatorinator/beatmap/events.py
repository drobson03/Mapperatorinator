"""Event-list helpers: grouping, merging, filtering and time-scaling the parser's (events, event_times) pairs."""
import dataclasses
from typing import Optional

from slider import Beatmap

from mapperatorinator.event import Event, EventType


BEAT_TYPES = [
    EventType.BEAT,
    EventType.MEASURE,
    EventType.TIMING_POINT,
]


TIMING_TYPES = BEAT_TYPES + [EventType.TIME_SHIFT]


TYPE_EVENTS = [
    EventType.CIRCLE,
    EventType.SPINNER,
    EventType.SPINNER_END,
    EventType.SLIDER_HEAD,
    EventType.BEZIER_ANCHOR,
    EventType.PERFECT_ANCHOR,
    EventType.CATMULL_ANCHOR,
    EventType.RED_ANCHOR,
    EventType.LAST_ANCHOR,
    EventType.SLIDER_END,
    EventType.BEAT,
    EventType.MEASURE,
    EventType.TIMING_POINT,
    EventType.KIAI,
    EventType.HOLD_NOTE,
    EventType.HOLD_NOTE_END,
    EventType.DRUMROLL,
    EventType.DRUMROLL_END,
    EventType.DENDEN,
    EventType.DENDEN_END,
    EventType.SCROLL_SPEED_CHANGE,
]


NON_TIMED_EVENTS = [
    EventType.BEZIER_ANCHOR,
    EventType.PERFECT_ANCHOR,
    EventType.CATMULL_ANCHOR,
    EventType.RED_ANCHOR,
]


TIMED_EVENTS = [
    EventType.CIRCLE,
    EventType.SPINNER,
    EventType.SPINNER_END,
    EventType.SLIDER_HEAD,
    EventType.LAST_ANCHOR,
    EventType.SLIDER_END,
    EventType.BEAT,
    EventType.MEASURE,
    EventType.TIMING_POINT,
    EventType.KIAI,
    EventType.HOLD_NOTE,
    EventType.HOLD_NOTE_END,
    EventType.DRUMROLL,
    EventType.DRUMROLL_END,
    EventType.DENDEN,
    EventType.DENDEN_END,
    EventType.SCROLL_SPEED_CHANGE,
]


def update_event_times(
        events: list[Event],
        event_times: list[int],
        end_time: Optional[float] = None,
) -> None:
    """Extends the event times list with the times of the new events if the event list is longer than the event times list.

    Args:
        events: List of events.
        event_times: List of event times.
        end_time: End time of the events, for interpolation.
    """
    start_index = len(event_times)
    end_index = len(events)

    if start_index == end_index:
        return

    current_time = 0 if len(event_times) == 0 else event_times[-1]
    for i in range(start_index, end_index):
        if events[i].type == EventType.TIME_SHIFT:
            current_time = events[i].value
        event_times.append(current_time)

    # Interpolate time for control point events
    # Walk backwards so control points interpolate towards the next timed event:
    # T-D-Start-D-CP-D-CP-T-D-LCP-T-D-End
    # 1-1-1-----1-1--1-1--7-7--7--9-9-9--
    # 1-1-1-----3-3--5-5--7-7--7--9-9-9--
    interpolate = False
    current_time = end_time if end_time is not None else event_times[-1]
    for i in range(end_index - 1, start_index - 1, -1):
        event = events[i]

        if event.type in TIMED_EVENTS:
            interpolate = False

        if event.type in NON_TIMED_EVENTS:
            interpolate = True

        if not interpolate:
            current_time = event_times[i]
            continue

        if event.type not in NON_TIMED_EVENTS:
            event_times[i] = current_time
            continue

        # Find the time of the first timed event and the number of control points between
        j = i
        count = 0
        other_time = current_time
        while 0 <= j < len(events):
            event2 = events[j]
            if event2.type == EventType.TIME_SHIFT:
                other_time = event_times[j]
                break
            if event2.type in NON_TIMED_EVENTS:
                count += 1
            j -= 1
        if j < 0:
            other_time = 0

        # Interpolate the time
        current_time = int((current_time - other_time) / (count + 1) * count + other_time)
        event_times[i] = current_time


def merge_events(events1: tuple[list[Event], list[int]], events2: tuple[list[Event], list[int]]) -> tuple[list[Event], list[int]]:
    """Merge two lists of events in a time sorted manner. Assumes both lists are sorted by time.

    Args:
        events1: List of events.
        events2: List of events.

    Returns:
        merged_events: Merged list of events.
        merged_event_times: Merged list of event times.
    """
    merged_events = []
    merged_event_times = []
    i = 0
    j = 0

    while i < len(events1[0]) and j < len(events2[0]):
        t1 = events1[1][i]
        t2 = events2[1][j]

        if t1 <= t2:
            merged_events.append(events1[0][i])
            merged_event_times.append(t1)
            i += 1
        else:
            merged_events.append(events2[0][j])
            merged_event_times.append(t2)
            j += 1

    merged_events.extend(events1[0][i:])
    merged_events.extend(events2[0][j:])
    merged_event_times.extend(events1[1][i:])
    merged_event_times.extend(events2[1][j:])
    return merged_events, merged_event_times


def events_of_type(events: list[Event], event_times: list[int], event_types: list[EventType]) -> tuple[list[Event], list[int]]:
    """Get all events of a specific type from a list of events.

    Args:
        events: List of events.
        event_times: List of event times.
        event_types: Types of event to keep.

    Returns:
        filtered_events: Filtered list of events.
    """
    new_events = []
    new_event_times = []
    for event, time in zip(events, event_times):
        if event.type in event_types:
            new_events.append(event)
            new_event_times.append(time)
    return new_events, new_event_times


def speed_events(events: tuple[list[Event], list[int]], speed: float) -> tuple[list[Event], list[int]]:
    """Change the speed of a list of events.

    Args:
        events: List of events.
        speed: Speed multiplier.

    Returns:
        sped_events: Sped up list of events.
    """
    sped_events = []
    for event in events[0]:
        if event.type == EventType.TIME_SHIFT:
            event.value = int(event.value / speed)
        sped_events.append(event)

    sped_event_times = []
    for t in events[1]:
        sped_event_times.append(int(t / speed))

    return sped_events, sped_event_times


@dataclasses.dataclass
class Group:
    event_type: EventType = None
    value: int = None
    time: int = 0
    x: float = None
    y: float = None
    new_combo: bool = False
    hitsounds: list[int] = dataclasses.field(default_factory=list)
    samplesets: list[int] = dataclasses.field(default_factory=list)
    additions: list[int] = dataclasses.field(default_factory=list)
    volumes: list[int] = dataclasses.field(default_factory=list)
    scroll_speed: float = None


def get_groups(
        events: list[Event],
        *,
        event_times: Optional[list[int]] = None,
) -> tuple[list[Group], list[list[int]]]:
    """Split a token event stream into hit-object groups; each group ends at its type event."""
    groups = []
    group = Group()
    group_indices = []
    indices = []
    for i, event in enumerate(events):
        indices.append(i)
        if event.type == EventType.TIME_SHIFT:
            group.time = event.value
        elif event.type == EventType.POS_X:
            group.x = event.value
        elif event.type == EventType.POS_Y:
            group.y = event.value
        elif event.type == EventType.NEW_COMBO:
            group.new_combo = True
        elif event.type == EventType.HITSOUND:
            group.hitsounds.append((event.value % 8) * 2)
            group.samplesets.append(((event.value // 8) % 3) + 1)
            group.additions.append(((event.value // 24) % 3) + 1)
        elif event.type == EventType.VOLUME:
            group.volumes.append(event.value)
        elif event.type == EventType.SCROLL_SPEED:
            group.scroll_speed = event.value / 100
        elif event.type in TYPE_EVENTS:
            group.event_type = event.type
            group.value = event.value
            if event_times is not None:
                group.time = event_times[i]
            groups.append(group)
            group = Group()
            group_indices.append(indices)
            indices = []

    if group.event_type is not None:
        groups.append(group)
        group_indices.append(indices)
    elif len(indices) > 0:
        group_indices[-1].extend(indices)

    return groups, group_indices


def get_hitsounded_status(beatmap: Beatmap) -> bool:
    notes = beatmap.hit_objects(stacking=False)
    for note in notes:
        if note.hitsound != 0:
            return True
    return False
