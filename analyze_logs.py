import pandas as pd
import matplotlib.pyplot as plt
import os

LOG_FILE = "logs/training_log_high_speed.csv"
OUT_FILE = "logs/episode_average_summary.csv"

def compute_episode_averages(log_file=LOG_FILE, out_file=OUT_FILE):

    df = pd.read_csv(log_file)

    required_cols = ["episode", "step", "actual_reward", "current_energy", "currentdrop_rate", "currentlatency"]
    for col in required_cols:
        if col not in df.columns:
            print(f"⚠️ Thiếu cột {col} trong file log.")
            return None

    grouped = df.groupby("episode").agg({
        "step": "count",
        "actual_reward": "mean",
        "current_energy": "mean",
        "currentconnected_ues": "mean",
        "currentdrop_rate": "mean",
        "currentlatency": "mean"
    }).reset_index()

    grouped.rename(columns={
        "step": "steps",
        "actual_reward": "avg_reward",
        "current_energy": "avg_energy",
        "currentdrop_rate": "avg_drop_rate",
        "currentlatency": "avg_latency"
    }, inplace=True)

    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    grouped.to_csv(out_file, index=False)

    print(f"✅ Đã lưu kết quả trung bình theo tập vào: {out_file}")
    print(grouped.head())

    return grouped


def plot_episode_curves(df, out_dir="logs"):
    if df is None or df.empty:
        print("⚠️ Không có dữ liệu để vẽ đồ thị.")
        return

    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(df["episode"], df["avg_reward"], label="Average Reward", marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Average Reward per Episode")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(out_dir, "avg_reward_curve.png"))
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(df["episode"], df["avg_drop_rate"], label="Average Drop Rate", color="r", marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Drop Rate (%)")
    plt.title("Average Drop Rate per Episode")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(out_dir, "avg_drop_rate_curve.png"))
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(df["episode"], df["avg_latency"], label="Average Latency", color="g", marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Latency (ms)")
    plt.title("Average Latency per Episode")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(out_dir, "avg_latency_curve.png"))
    plt.close()

    print("✅ Đã lưu đồ thị trung bình: reward / drop rate / latency")


if __name__ == "__main__":
    df_avg = compute_episode_averages()
    plot_episode_curves(df_avg)
