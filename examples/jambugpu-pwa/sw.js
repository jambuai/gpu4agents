const CACHE = "jambugpu-shell-v2";
const SHELL = ["/manifest.json", "/static/icon-192.png", "/static/icon-512.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

// API calls and the page itself ("/"): always network-first - this is a
// live local control panel, never serve a stale cached copy of it. Only
// static assets (icons, manifest) fall back to cache when offline.
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  const isShellAsset = SHELL.includes(url.pathname);

  if (!isShellAsset) {
    e.respondWith(
      fetch(e.request).catch(() =>
        url.pathname.startsWith("/api/")
          ? new Response("{}", { status: 503 })
          : caches.match(e.request)
      )
    );
    return;
  }

  e.respondWith(
    fetch(e.request)
      .then((res) => {
        const copy = res.clone();
        caches.open(CACHE).then((c) => c.put(e.request, copy));
        return res;
      })
      .catch(() => caches.match(e.request))
  );
});
