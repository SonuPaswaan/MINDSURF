document.getElementById("capture").addEventListener("click", async () => {
  let [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  
  const data = {
    url: tab.url,
    title: tab.title,
    content:tab.content,
    timestamp: new Date().toISOString()
  };

  // Save to local storage
  chrome.storage.local.set({ capturedData: data }, () => {
    document.getElementById("status").textContent = "Saved locally!";
  });

  // (Optional) Send to backend API
//   fetch("https://your-backend-api.com/save", {
//     method: "POST",
//     headers: { "Content-Type": "application/json" },
//     body: JSON.stringify(data)
//   }).then(res => {
//     if (res.ok) {
//       document.getElementById("status").textContent = "Sent to backend!";
//     }
//   });
});
