"""One-thread unit embeddings, kept out of the original 500-character piece cache."""

from __future__ import annotations


class UnitEncoder:
    def __init__(self, model):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        from turnbook.local_embedder import LocalEmbedder, model_paths

        tokenizer, graph = model_paths(model)
        self.tokenizer = LocalEmbedder._tok
        if self.tokenizer is None:
            self.tokenizer = Tokenizer.from_file(tokenizer)
            self.tokenizer.enable_truncation(256)
            self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
        self.model = model

    def encode(self, texts):
        import numpy as np

        from turnbook.local_embedder import CLS_POOLED, prefixes

        marker = prefixes(self.model)[1]
        encoded = self.tokenizer.encode_batch([marker + t.strip()[:2000] for t in texts])
        ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in {i.name for i in self.session.get_inputs()}:
            feed["token_type_ids"] = np.zeros_like(ids)
        outputs = self.session.run(None, feed)
        names = [o.name for o in self.session.get_outputs()]
        if "sentence_embedding" in names:
            pooled = outputs[names.index("sentence_embedding")].astype(np.float32)
        elif self.model.startswith(CLS_POOLED):
            pooled = outputs[0][:, 0].copy()
        else:
            weights = mask[..., None].astype(np.float32)
            pooled = (outputs[0] * weights).sum(1) / np.clip(weights.sum(1), 1e-9, None)
        pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        return pooled.tolist()
