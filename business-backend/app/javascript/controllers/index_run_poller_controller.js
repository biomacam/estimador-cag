import { Controller } from "@hotwired/stimulus"

// Connects to data-controller="index-run-poller"
// Polls the catalog ingestion job's `status` endpoint (JSON) every ~1.5s while it
// runs and reloads the page once it reaches a terminal state.
export default class extends Controller {
  static targets = ["status", "processed"]
  static values = { url: String, finished: Boolean }

  connect() {
    if (this.finishedValue) return
    this.poll()
    this.interval = setInterval(() => this.poll(), 1500)
  }

  disconnect() {
    if (this.interval) clearInterval(this.interval)
  }

  async poll() {
    try {
      const response = await fetch(this.urlValue, { headers: { Accept: "application/json" } })
      if (!response.ok) return
      const data = await response.json()
      if (this.hasStatusTarget) this.statusTarget.textContent = data.status
      if (this.hasProcessedTarget) this.processedTarget.textContent = data.documents_count
      if (data.finished) {
        clearInterval(this.interval)
        window.location.reload()
      }
    } catch (_e) {
      // Transient network error — keep polling.
    }
  }
}