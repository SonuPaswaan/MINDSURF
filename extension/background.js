// Set your backend API URL
const API_URL = "http://localhost:5000/log_browsing";
// Scraper API URL
const SCRAPER_API_URL = "http://localhost:8000/analyze_url";

// Generate or get a userId
function getUserId(callback) {
  chrome.storage.local.get("userId", data => {
    if (data.userId) {
      callback(data.userId);
    } else {
      const newId = "user_" + Math.random().toString(36).substring(2, 10);
      chrome.storage.local.set({ userId: newId }, () => callback(newId));
    }
  });
}

// Listen for completed page loads
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status === "complete" && tab.url && tab.url.startsWith("http")) {
    getUserId(userId => {
      const logEntry = {
        userId: userId,
        url: tab.url,
        title: tab.title || "",
        timestamp: new Date().toISOString()
      };

      // Send to backend
      fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(logEntry)
      })
      .then(res => res.json())
      .then(data => console.log("✅ Saved to backend:", data))
      .catch(err => console.error("❌ API error:", err));

      // Also send URL to scraper for analysis
      fetch(SCRAPER_API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: tab.url })
      })
      .then(res => res.json())
      .then(data => console.log("✅ Sent to scraper:", data))
      .catch(err => console.error("❌ Scraper API error:", err));
    });
  }
});