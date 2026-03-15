/**
 * Smart Traffic AI — Dashboard Controller
 * ==========================================
 * Polls the Flask API every 2 seconds and updates the dashboard UI.
 * Handles traffic signal visualization, alerts, and user controls.
 */

// === Configuration ===
const API_BASE = window.location.origin + "/api";
const POLL_INTERVAL = 2000; // 2 seconds
const LANES = ["north", "south", "east", "west"];

// === State ===
let currentState = {
    signals: { north: "red", south: "red", east: "red", west: "red" },
    counts: { north: 0, south: 0, east: 0, west: 0 },
    mode: "initializing",
    emergencyDetected: false,
    accidentDetected: false,
    connected: false,
    showVideo: false,
};

// === API Functions ===

async function fetchJSON(endpoint) {
    try {
        const response = await fetch(`${API_BASE}${endpoint}`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return await response.json();
    } catch (err) {
        console.warn(`API error (${endpoint}):`, err.message);
        return null;
    }
}

async function postJSON(endpoint, data = {}) {
    try {
        const response = await fetch(`${API_BASE}${endpoint}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return await response.json();
    } catch (err) {
        console.error(`API error (${endpoint}):`, err.message);
        return null;
    }
}

// === Update Functions ===

function updateSignals(signals) {
    if (!signals) return;

    LANES.forEach((lane) => {
        const state = signals[lane] || "red";
        const lightEl = document.getElementById(`light-${lane}`);
        const statSignalEl = document.getElementById(`stat-signal-${lane}`);

        if (lightEl) {
            // Clear all active bulbs
            lightEl.querySelectorAll(".bulb").forEach((b) => b.classList.remove("active"));

            // Activate the correct bulb
            const bulb = lightEl.querySelector(`.bulb.${state}`);
            if (bulb) bulb.classList.add("active");
        }

        if (statSignalEl) {
            statSignalEl.className = `stat-signal signal-${state}`;
        }
    });

    currentState.signals = signals;
}

function updateCounts(counts) {
    if (!counts) return;

    const total = Object.values(counts).reduce((a, b) => a + b, 0);
    const maxCount = Math.max(...Object.values(counts), 1);

    // Update intersection display
    LANES.forEach((lane) => {
        const count = counts[lane] || 0;
        const countEl = document.getElementById(`count-${lane}`);
        const barEl = document.getElementById(`bar-${lane}`);
        const statCountEl = document.getElementById(`stat-count-${lane}`);
        const statItemEl = document.getElementById(`stat-${lane}`);

        if (countEl) countEl.textContent = count;
        if (barEl) barEl.style.width = `${(count / maxCount) * 100}%`;
        if (statCountEl) statCountEl.textContent = count;

        // Highlight busiest lane
        if (statItemEl) {
            statItemEl.classList.toggle("busiest", count === maxCount && count > 0);
        }
    });

    // Update total badge
    const totalBadge = document.getElementById("total-vehicles-badge");
    if (totalBadge) totalBadge.textContent = `${total} vehicles`;

    currentState.counts = counts;
}

function updateMode(mode) {
    if (!mode) return;

    const badge = document.getElementById("system-mode-badge");
    if (badge) {
        badge.textContent = mode.toUpperCase();
        badge.className = `badge mode-${mode}`;
    }

    currentState.mode = mode;
}

function updateEmergency(data) {
    if (!data) return;

    const card = document.getElementById("emergency-section");
    const chip = document.getElementById("emergency-status-chip");
    const icon = document.getElementById("emergency-icon");
    const message = document.getElementById("emergency-message");
    const laneLabel = document.getElementById("emergency-lane-label");
    const laneName = document.getElementById("emergency-lane-name");

    const detected = data.emergency_detected;

    if (card) card.classList.toggle("active", detected);

    if (chip) {
        chip.textContent = detected ? "DETECTED" : "Clear";
        chip.className = `status-chip ${detected ? "status-warning" : "status-clear"}`;
    }

    if (message) {
        message.textContent = detected
            ? "🚨 Emergency vehicle detected! Giving priority signal."
            : "No emergency vehicles detected";
    }

    if (laneLabel) laneLabel.style.display = detected ? "block" : "none";
    if (laneName && data.emergency_lane) {
        laneName.textContent = data.emergency_lane.toUpperCase();
    }

    // Show alert banner
    if (detected && !currentState.emergencyDetected) {
        showAlert(
            `🚑 Emergency vehicle detected in ${(data.emergency_lane || "unknown").toUpperCase()} lane — giving priority!`,
            "emergency"
        );
    }

    currentState.emergencyDetected = detected;
}

function updateAccident(data) {
    if (!data) return;

    const card = document.getElementById("accident-section");
    const chip = document.getElementById("accident-status-chip");
    const message = document.getElementById("accident-message");
    const confEl = document.getElementById("accident-confidence");
    const confValEl = document.getElementById("accident-confidence-value");
    const clearBtn = document.getElementById("btn-clear-accident");

    const detected = data.accident_detected;

    if (card) card.classList.toggle("active", detected);

    if (chip) {
        chip.textContent = detected ? "ALERT" : "Clear";
        chip.className = `status-chip ${detected ? "status-alert" : "status-clear"}`;
    }

    if (message) {
        message.textContent = detected
            ? "⚠️ Accident detected! All signals set to RED. Emergency services notified."
            : "No accidents detected";
    }

    if (confEl) confEl.style.display = detected ? "block" : "none";
    if (confValEl) {
        confValEl.textContent = `${((data.accident_confidence || 0) * 100).toFixed(1)}%`;
    }
    if (clearBtn) clearBtn.style.display = detected ? "inline-block" : "none";

    // Show alert banner
    if (detected && !currentState.accidentDetected) {
        showAlert(
            "💥 ACCIDENT DETECTED — All signals set to RED. Emergency services alerted!",
            "accident"
        );
    }

    currentState.accidentDetected = detected;
}

function updateHistory(data) {
    if (!data || !data.history) return;

    const list = document.getElementById("history-list");
    if (!list) return;

    const history = data.history.slice().reverse(); // Most recent first

    if (history.length === 0) {
        list.innerHTML = '<div class="history-empty">Waiting for data...</div>';
        return;
    }

    list.innerHTML = history
        .map((item) => {
            const time = new Date(item.timestamp * 1000).toLocaleTimeString();
            const dotClass = `dot-${item.new_state}`;
            return `
                <div class="history-item mode-${item.mode}">
                    <span class="history-time">${time}</span>
                    <span class="history-lane">${item.lane}</span>
                    <span class="history-change">
                        <span class="history-dot dot-${item.old_state}"></span>
                        →
                        <span class="history-dot ${dotClass}"></span>
                        ${item.new_state.toUpperCase()}
                    </span>
                    <span class="history-reason" title="${item.reason}">${item.reason}</span>
                </div>
            `;
        })
        .join("");
}

function updateTimestamp() {
    const el = document.getElementById("last-update");
    if (el) {
        el.textContent = new Date().toLocaleTimeString();
    }
}

// === Alert Banner ===

function showAlert(message, type = "accident") {
    const banner = document.getElementById("alert-banner");
    const text = document.getElementById("alert-text");

    if (banner && text) {
        text.textContent = message;
        banner.className = `alert-banner ${type}`;
        banner.style.display = "block";
    }
}

function hideAlert() {
    const banner = document.getElementById("alert-banner");
    if (banner) banner.style.display = "none";
}

// === Live Video Feed ===

function updateVideoFeed(data) {
    const container = document.getElementById("live-video-container");
    const feed = document.getElementById("live-video-feed");
    const intersection = document.getElementById("intersection");

    if (currentState.showVideo && data && data.frame) {
        feed.src = `data:image/jpeg;base64,${data.frame}`;
        container.style.display = "block";
        intersection.style.display = "none";
    } else {
        container.style.display = "none";
        intersection.style.display = "block";
    }
}

// === Connection Status ===

function setConnected(connected) {
    const el = document.getElementById("connection-status");
    if (el) {
        const dot = el.querySelector(".pulse-dot");
        const label = el.querySelector("span:last-child");
        if (dot) dot.style.background = connected ? "var(--accent-green)" : "var(--accent-red)";
        if (label) label.textContent = connected ? "Live" : "Offline";
    }
    currentState.connected = connected;
}

// === Main Poll Loop ===

async function pollData() {
    // Fetch all data in parallel
    const [status, counts, emergency, accident, history, videoReq] = await Promise.all([
        fetchJSON("/status"),
        fetchJSON("/vehicle-counts"),
        fetchJSON("/emergency"),
        fetchJSON("/accident"),
        fetchJSON("/history?limit=15"),
        currentState.showVideo ? fetchJSON("/video-feed") : Promise.resolve(null),
    ]);

    if (status) {
        setConnected(true);
        updateSignals(status.signals);
        updateMode(status.mode);
    } else {
        setConnected(false);
    }

    if (counts) updateCounts(counts.counts);
    if (emergency) updateEmergency(emergency);
    if (accident) updateAccident(accident);
    if (history) updateHistory(history);
    updateVideoFeed(videoReq);

    updateTimestamp();
}

// === Faster Video Polling ===
// The stats poll every 2s, but we want video to update faster (3 FPS) if active
setInterval(async () => {
    if (currentState.showVideo && currentState.connected) {
        const videoReq = await fetchJSON("/video-feed");
        updateVideoFeed(videoReq);
    }
}, 333);

// === Event Handlers ===

function setupEventListeners() {
    // Toggle Live Video
    const toggleVideoBtn = document.getElementById("toggle-video-btn");
    if (toggleVideoBtn) {
        toggleVideoBtn.addEventListener("click", () => {
            currentState.showVideo = !currentState.showVideo;
            toggleVideoBtn.textContent = currentState.showVideo ? "🚦 Show Intersection" : "🎬 Show Live Feed";
            toggleVideoBtn.className = currentState.showVideo ? "btn btn-small btn-primary" : "btn btn-small btn-outline";
            // Force an immediate update
            updateVideoFeed(null); 
        });
    }

    // Dismiss alert
    const dismissBtn = document.getElementById("alert-dismiss");
    if (dismissBtn) dismissBtn.addEventListener("click", hideAlert);

    // Force all red
    const forceRedBtn = document.getElementById("btn-force-red");
    if (forceRedBtn) {
        forceRedBtn.addEventListener("click", async () => {
            await postJSON("/control/force-red");
            showAlert("🛑 All signals forced to RED", "accident");
        });
    }

    // Simulate emergency
    const simEmergencyBtn = document.getElementById("btn-sim-emergency");
    if (simEmergencyBtn) {
        simEmergencyBtn.addEventListener("click", async () => {
            const lanes = ["north", "south", "east", "west"];
            const lane = lanes[Math.floor(Math.random() * lanes.length)];
            await postJSON("/simulate", {
                emergency: true,
                emergency_lane: lane,
            });
        });
    }

    // Simulate accident
    const simAccidentBtn = document.getElementById("btn-sim-accident");
    if (simAccidentBtn) {
        simAccidentBtn.addEventListener("click", async () => {
            await postJSON("/simulate", { accident: true });
        });
    }

    // Clear all
    const clearAllBtn = document.getElementById("btn-clear-all");
    if (clearAllBtn) {
        clearAllBtn.addEventListener("click", async () => {
            await postJSON("/control/clear-accident");
            hideAlert();
        });
    }

    // Clear accident button (in accident panel)
    const clearAccidentBtn = document.getElementById("btn-clear-accident");
    if (clearAccidentBtn) {
        clearAccidentBtn.addEventListener("click", async () => {
            await postJSON("/control/clear-accident");
            hideAlert();
        });
    }

    // Refresh history
    const refreshHistoryBtn = document.getElementById("btn-refresh-history");
    if (refreshHistoryBtn) {
        refreshHistoryBtn.addEventListener("click", async () => {
            const history = await fetchJSON("/history?limit=15");
            if (history) updateHistory(history);
        });
    }
}

// === Initialize ===

document.addEventListener("DOMContentLoaded", () => {
    console.log("🚦 Smart Traffic AI Dashboard initialized");
    setupEventListeners();

    // Initial poll
    pollData();

    // Start polling loop
    setInterval(pollData, POLL_INTERVAL);
});
