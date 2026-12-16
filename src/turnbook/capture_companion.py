"""Compatibility services for capture input, packing and model migration.

Native capture owns sharing, including publication, pull and durable deletion.
"""

from pathlib import Path


def handle(service, request):
    if Path(request["db"]).resolve() != service.db_path.resolve():
        raise ValueError("other_store")
    action = request.get("action")
    if action == "redact":
        from turnbook.conversation_memory import _redact

        text, count = _redact(
            request["text"], preserve_source=request.get("preserve_source", False)
        )
        return {"text": text, "redaction_count": count}
    if action in ("prepare", "cleanup"):
        from turnbook import capture_prepare

        operation = capture_prepare.prepare if action == "prepare" else capture_prepare.cleanup
        return {"plan": operation({**request["request"], "db": str(service.db_path)})}
    if action == "packing_allowed":
        from turnbook.packing import older_processes

        return {"allowed": not older_processes()}
    if action == "migration_model":
        from turnbook.local_embedder import GEMMA, model_paths

        tokenizer, graph = model_paths(GEMMA)
        return {"model": GEMMA, "tokenizer": tokenizer, "onnx": graph}
    raise ValueError("unknown capture companion action")
