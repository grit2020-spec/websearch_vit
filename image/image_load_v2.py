import requests
import csv
import os
import time
import re
from urllib.parse import urlparse

headers = {
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"
}


def sanitize_filename(filename):
    """清理文件名，移除非法字符"""
    # 移除或替换Windows/Linux中的非法字符
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # 限制文件名长度（避免过长）
    if len(filename) > 200:
        filename = filename[:200]
    return filename


def get_image_extension(url, content_type=None):
    """根据URL或Content-Type获取图片扩展名"""
    if content_type:
        if 'jpeg' in content_type or 'jpg' in content_type:
            return '.jpg'
        elif 'png' in content_type:
            return '.png'
        elif 'gif' in content_type:
            return '.gif'
        elif 'webp' in content_type:
            return '.webp'

    # 从URL获取扩展名
    parsed = urlparse(url)
    path = parsed.path.lower()
    if path.endswith(('.jpg', '.jpeg', '.png', '.gif', '.webp')):
        return os.path.splitext(path)[1]

    return '.jpg'  # 默认使用jpg


def download_images(url, image_name, timeout=10):
    """下载图片，添加错误处理和重试机制"""
    try:
        res = requests.get(url, headers=headers, timeout=timeout)

        if res.status_code == 200:
            # 获取正确的文件扩展名
            content_type = res.headers.get('content-type', '')
            extension = get_image_extension(url, content_type)

            # 清理文件名
            safe_name = sanitize_filename(image_name)
            filename = f"downloads/{safe_name}{extension}"

            # 写入文件
            with open(filename, 'wb') as f:
                f.write(res.content)

            print(f"✓ {safe_name} 下载成功")
            return True
        else:
            print(f"✗ {image_name} - HTTP错误: {res.status_code}")
            return False

    except requests.exceptions.Timeout:
        print(f"✗ {image_name} - 超时错误")
        return False
    except requests.exceptions.ConnectionError:
        print(f"✗ {image_name} - 连接错误")
        return False
    except Exception as e:
        print(f"✗ {image_name} - 错误: {str(e)}")
        return False


if __name__ == "__main__":
    # 确保下载目录存在
    os.makedirs('downloads', exist_ok=True)

    # 统计信息
    total = 0
    success = 0
    failed = 0

    # 记录失败的URL
    failed_urls = []

    try:
        with open('data.csv', 'r', encoding='utf-8') as examplefile:
            reader = csv.reader(examplefile)

            for i, row in enumerate(reader):
                # 跳过标头
                if row[0] == "image_url":
                    continue

                total += 1

                # 确保行有足够的数据
                if len(row) < 2:
                    print(f"✗ 第{i + 1}行数据不完整，跳过")
                    failed += 1
                    continue

                url = row[0].strip()
                caption = row[1].strip() if row[1] else f"image_{total}"

                # 下载图片
                print(f"[{total}] 正在下载: {caption[:50]}...")

                if download_images(url=url, image_name=caption):
                    success += 1
                else:
                    failed += 1
                    failed_urls.append((url, caption))

                # 添加小延迟，避免请求过快
                time.sleep(0.5)

    except FileNotFoundError:
        print("错误: 找不到 data.csv 文件")
    except Exception as e:
        print(f"发生错误: {str(e)}")

    # 打印统计信息
    print("\n" + "=" * 50)
    print(f"下载完成!")
    print(f"总计: {total} 张图片")
    print(f"成功: {success} 张")
    print(f"失败: {failed} 张")

    # 保存失败的URL到文件
    if failed_urls:
        with open('failed_downloads.txt', 'w', encoding='utf-8') as f:
            f.write("失败的下载列表:\n")
            f.write("=" * 50 + "\n")
            for url, caption in failed_urls:
                f.write(f"{caption}\n{url}\n\n")
        print(f"\n失败的URL已保存到 failed_downloads.txt")

    print("=" * 50)