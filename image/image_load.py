import requests
import csv
headers = {"user-agent":
"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"}
#下载图片
def download_images(url = "url",image_name = "image"):
    res = requests.get(url,headers=headers)
    # if res.status_code == 200:
    img = res.content
    filename = "downloads/"+ image_name +'.jpg'
    with open(filename, 'wb') as f:
        f.write(img)
    print(f"{image_name} downloaded")
    # else:
    #     print(f"error:{image_name}没有被下载成功")

if __name__ == "__main__":
    examplefile = open('data.csv','r')
    reader = csv.reader(examplefile)
    for row in reader:
        #避免读标头
        if row[0] == "image_url":
            continue
        # 对每一个列表进行操作 row[0]是url，row[1]是caption
        try:
            download_images(url = row[0],image_name= row[1])
        except Exception as e:
            print(e)
            break
    print("done")


