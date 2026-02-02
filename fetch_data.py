import wikipedia

# 1. Set the topic you want to download
topic = "Tesla, Inc." 

try:
    # 2. Fetch the page content
    # auto_suggest=False ensures it gets the exact title you want
    page = wikipedia.page(topic, auto_suggest=False)
    
    # 3. Save it to a .txt file
    filename = "tesla.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(page.content)
    
    print(f"✅ Successfully saved '{topic}' to {filename}")

except wikipedia.exceptions.DisambiguationError as e:
    print(f"❌ Topic is too broad. Try one of these: {e.options[:5]}")
except wikipedia.exceptions.PageError:
    print("❌ Page not found. Check your spelling!")