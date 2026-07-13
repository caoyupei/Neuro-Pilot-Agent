import sys
import os

def main():
    """
    主函数：程序入口点，包含基础错误处理机制
    - 捕获系统级异常（如键盘中断、内存不足）
    - 处理文件/路径相关错误（如 FileNotFoundError、PermissionError）
    - 提供清晰的错误提示和退出码
    """
    try:
        # 示例：尝试读取 hello.py 文件以演示错误处理
        hello_path = "hello.py"
        if not os.path.exists(hello_path):
            raise FileNotFoundError(f"预期文件不存在: {hello_path}")
        
        with open(hello_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        print("✅ 成功读取 hello.py 内容:")
        print("-" * 40)
        print(content[:200] + "..." if len(content) > 200 else content)
        print("-" * 40)

    except KeyboardInterrupt:
        print("\n⚠️  用户中断执行 (Ctrl+C)")
        sys.exit(130)  # 标准 Unix 信号码
    except MemoryError:
        print("❌ 内存不足，无法继续执行")
        sys.exit(12)
    except FileNotFoundError as e:
        print(f"❌ 文件错误: {e}")
        sys.exit(1)
    except PermissionError as e:
        print(f"❌ 权限错误: 无权访问指定资源 — {e}")
        sys.exit(13)
    except UnicodeDecodeError as e:
        print(f"❌ 编码错误: 文件 '{hello_path}' 不是有效的 UTF-8 格式 — {e}")
        sys.exit(22)
    except Exception as e:
        # 捕获所有未预期异常，便于调试但不暴露敏感信息
        print(f"❌ 未预期错误: {type(e).__name__}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()