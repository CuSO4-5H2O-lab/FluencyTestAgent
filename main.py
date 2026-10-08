"""Video Agent 入口。"""
import sys
from dotenv import load_dotenv
load_dotenv()
from agent.graph import build_graph


def main():
    if len(sys.argv) < 2:
        print("用法: uv run main.py <video_path>")
        sys.exit(1)

    video_path = sys.argv[1]

    graph = build_graph()
    initial_state = {
        "video_path": video_path,
        "metadata": None,
        "frame_drops": None,
        "stutter": None,
        "freeze": None,
        "optical_flow": None,
        "ssim": None,
        "reasoning": None,  # ← 新增
        "iteration": 0,
        "messages": [],
        "report": None,
    }

    result = graph.invoke(initial_state)
    print(result["report"])


if __name__ == "__main__":
    main()