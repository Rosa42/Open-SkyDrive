"""Single-image CUDA graphs for the image-only path of the verified spatial tower."""

import numpy as np
import onnx
import onnxruntime as ort
from tower import Tower, LM, preprocess, unit, elapsed, perf_counter, session


class FixedSession:
    def __init__(self, graph, size, capture):
        model = onnx.load_from_string(graph)
        g = model.graph
        inp = g.input[0]
        language = inp.name == "inputs_embeds"
        slots = (size[0] // 48) * (size[1] // 48)
        shape = [1, slots + 4, 512] if language else [1, slots * 9, 768]
        out_shape = [1, slots + 4, 768] if language else [1, slots, 512]
        if language:
            assert g.input[1].name == "attention_mask" and g.output[1].name == LM
            g.initializer.append(onnx.numpy_helper.from_array(np.ones(shape[:2], np.int64), "attention_mask"))
            del g.input[1]
            del g.output[0]
            # Drop the final whole-image average, not used by any ROI.
            needed = {LM}
            for i in reversed(range(len(g.node))):
                node = g.node[i]
                if needed.intersection(node.output):
                    needed.update(node.input)
                else:
                    del g.node[i]
            for i in reversed(range(len(g.initializer))):
                if g.initializer[i].name not in needed:
                    del g.initializer[i]
        for tensor, dims in [(inp, shape), (g.output[0], out_shape)]:
            for dim, value in zip(tensor.type.tensor_type.shape.dim, dims, strict=True):
                dim.dim_value = value
        del g.value_info[:]
        onnx.checker.check_model(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        ep = "CUDAExecutionProvider"
        if ep not in ort.get_available_providers():
            raise RuntimeError("CUDA required")
        self.sess = ort.InferenceSession(
            model.SerializeToString(), opts, providers=[(ep, {"enable_cuda_graph": str(int(capture))})]
        )
        self.sess.disable_fallback()
        if self.sess.get_providers()[0] != ep:
            raise RuntimeError("CUDA unavailable")
        self.input = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, "cuda", 0)
        self.output = ort.OrtValue.ortvalue_from_shape_and_type(out_shape, np.float32, "cuda", 0)
        self.io = self.sess.io_binding()
        self.io.bind_ortvalue_input(inp.name, self.input)
        self.io.bind_ortvalue_output(g.output[0].name, self.output)

    def __call__(self, x):
        if x.shape != tuple(self.input.shape()) or x.dtype != np.float32 or not x.flags.c_contiguous:
            raise ValueError("wrong shape or layout")
        self.input.update_inplace(x)
        self.sess.run_with_iobinding(self.io)
        return self.io.copy_outputs_to_cpu()[0]


class FixedTower(Tower):
    def __init__(self, size, capture=True):
        super().__init__(size, backend=lambda buf, _: FixedSession(buf, size, capture), lean=True)
        w, h = size
        n = (w // 48) * (h // 48)
        self.template = self.ref.lookup(
            np.array([2, 255999, *([258880] * n), 258882, 1], np.int64), self.root / "native-embedding.bin"
        )

    def text(self, names):
        # Text has variable length. Use a separate temporary CPU session once per menu.
        text = session(str(self.root / self.ref.TEXT), 2)
        rows = []
        for name in names:
            x, mask, _, _ = self.ref.prepare(self.root, name)
            rows.append(text.run(["embedding"], {"inputs_embeds": x, "attention_mask": mask})[0][0])
        return unit(np.stack(rows))

    def forward(self, image):
        t = perf_counter()
        x, tr = preprocess(image, self.size)
        a = perf_counter()
        slots = self.vision(x)
        self.calls += 1
        v = elapsed(a)
        b = perf_counter()
        self.template[:, 2:-2] = slots
        tokens = self.language(self.template)
        lm = elapsed(b)
        w, h = self.size
        z = dict(Slots=slots.reshape(h // 48, w // 48, 512), LM=tokens[:, 2:-2].reshape(h // 48, w // 48, 768))
        return z, tr, dict(vision=v, lm=lm, total=elapsed(t))
