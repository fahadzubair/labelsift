from sketch_vision.find_lessons import lessons


def test_only_drawing_lessons_are_found_and_each_once():
    names = ["Draw a Crab", "Drawer Repair", "Paint a Fence", "sketch a Horse", "Withdraw Money", None, "Draw a Panda"]
    rows = [{"video_id": str(i), "task_name": n} for i, n in enumerate(names)] + [{"video_id": "0", "task_name": "Draw a Crab"}]
    assert [(f["video_id"], f["topic"]) for f in lessons(rows)] == [("0", "Draw a Crab"), ("3", "sketch a Horse"), ("6", "Draw a Panda")]
