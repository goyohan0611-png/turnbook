"""Read an exact captured turn from a caller-provided SQLite connection."""

from turnbook.packing import row_text


def open_original(database, source, turn_id):
    path, _, ordinal = source.rpartition(":")
    if not path or not ordinal.isdecimal():
        raise ValueError("Use the path and turn number after the source client name")
    row = database.execute(
        "SELECT * FROM conversation_turns WHERE turn_id=? AND source_path=? AND source_ordinal=?",
        (turn_id, path, int(ordinal)),
    ).fetchone()
    if row is None:
        raise ValueError("No turn matches that source and turn ID in the local snapshot")
    return row_text(row)
