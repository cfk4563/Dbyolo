import os

# 获取CPU逻辑核心数（超线程会显示更多，如8核16线程会返回16）
cpu_count = os.cpu_count()
print(f"系统CPU逻辑核心数: {cpu_count}")

# 推荐的num_workers值（留出1个核心给主线程）
recommend_num_workers = cpu_count - 1 if cpu_count > 1 else 0
print(f"推荐的num_workers值: {recommend_num_workers}")