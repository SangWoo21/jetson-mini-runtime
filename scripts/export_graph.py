"""2주차 준비: ONNX 그래프에서 중간 텐서의 '크기'와 '생존 구간'을 뽑아 텍스트로 저장.

출력 형식 (한 줄에 텐서 하나):
    <name> <bytes> <def_step> <last_use_step>
- def_step: 이 텐서를 만드는 노드의 순번 (그래프 입력은 0)
- last_use_step: 이 텐서를 마지막으로 읽는 노드의 순번 (그래프 출력은 노드 수 = 끝까지 생존)

설계 이유
- ONNX 노드는 스펙상 위상 정렬(실행 가능한 순서)되어 있으므로 노드 순번을 '시간'으로 쓴다.
- 가중치(initializer)는 처음부터 끝까지 필요한 고정 데이터라 재사용 대상이 아니므로 제외한다.
- shape inference로 모든 중간 텐서 shape을 채운 뒤 크기를 계산한다 (FP32 = 4바이트).
- 파싱은 Python(onnx 라이브러리)에 맡기고, 메모리 플래너 본체는 C++로 직접 구현한다.
"""
import argparse

import onnx
from onnx import shape_inference

ELEM_SIZE = {onnx.TensorProto.FLOAT: 4, onnx.TensorProto.FLOAT16: 2,
             onnx.TensorProto.INT64: 8, onnx.TensorProto.INT32: 4}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default="models/resnet18.onnx")
    p.add_argument("--out", default="models/resnet18_graph.txt")
    args = p.parse_args()

    m = shape_inference.infer_shapes(onnx.load(args.onnx))
    g = m.graph
    weights = {t.name for t in g.initializer}

    info = {}  # name -> bytes
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        if vi.name in weights:
            continue
        tt = vi.type.tensor_type
        n = ELEM_SIZE.get(tt.elem_type, 4)
        for d in tt.shape.dim:
            if d.dim_value <= 0:
                raise SystemExit(f"unknown dim in {vi.name}")
            n *= d.dim_value
        info[vi.name] = n

    n_nodes = len(g.node)
    def_step = {t.name: 0 for t in g.input if t.name not in weights}
    last_use = {}
    for step, node in enumerate(g.node, start=1):
        for t in node.input:
            if t in info:
                last_use[t] = step
        for t in node.output:
            def_step[t] = step
    for t in g.output:
        last_use[t.name] = n_nodes + 1  # 출력은 끝까지 살아 있어야 한다

    rows = [(t, info[t], def_step[t], last_use.get(t, def_step[t]))
            for t in info if t in def_step]
    rows.sort(key=lambda r: r[2])
    with open(args.out, "w") as f:
        for r in rows:
            f.write(f"{r[0]} {r[1]} {r[2]} {r[3]}\n")

    total = sum(r[1] for r in rows)
    print(f"nodes={n_nodes} tensors={len(rows)} naive_total={total} bytes "
          f"({total / 2**20:.2f} MiB) -> {args.out}")


if __name__ == "__main__":
    main()
