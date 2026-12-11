const messagesEl = document.getElementById("messages");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const resetBtn = document.getElementById("resetBtn");
const starterPromptsEl = document.getElementById("starterPrompts");
const quickRepliesEl = document.getElementById("quickReplies");

const threadIdDisplay = document.getElementById("threadIdDisplay");
const statusBadge = document.getElementById("statusBadge");
const intentBadge = document.getElementById("intentBadge");
const slotsList = document.getElementById("slotsList");
const missingSlotsEl = document.getElementById("missingSlots");
const toolsUsedEl = document.getElementById("toolsUsed");
const bookingResultCard = document.getElementById("bookingResultCard");
const confirmationIdEl = document.getElementById("confirmationId");
const confirmationSummaryEl = document.getElementById("confirmationSummary");
const savedBookingsList = document.getElementById("savedBookingsList");
const savedThreadsList = document.getElementById("savedThreadsList");

function getOrCreateUserId() {
  try {
    let uid = localStorage.getItem("booking_agent_user_id");
    if (!uid) {
      uid = "user-" + Math.random().toString(36).slice(2, 10);
      localStorage.setItem("booking_agent_user_id", uid);
    }
    return uid;
  } catch {
    return "default";
  }
}

function getSavedThreadId() {
  try {
    return localStorage.getItem("booking_agent_thread_id") || null;
  } catch {
    return null;
  }
}

function saveThreadId(threadId) {
  currentThreadId = threadId;
  try {
    if (threadId) {
      localStorage.setItem("booking_agent_thread_id", threadId);
    } else {
      localStorage.removeItem("booking_agent_thread_id");
    }
  } catch {
    // Ignore storage errors in restricted contexts
  }
}

const currentUserId = getOrCreateUserId();
let currentThreadId = getSavedThreadId();

function renderFormattedText(container, text) {
  const parts = String(text).split(/(\*\*[\s\S]+?\*\*)/g);
  parts.forEach((part) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      container.appendChild(strong);
    } else if (part) {
      container.appendChild(document.createTextNode(part));
    }
  });
}

function appendMessage(role, text) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  renderFormattedText(bubble, text);

  wrapper.appendChild(bubble);
  messagesEl.appendChild(wrapper);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrapper;
}

function renderTapControls(wrapper, tapControls, intent) {
  if (!tapControls || tapControls.length === 0) return;

  const card = document.createElement("div");
  card.className = "tap-card";
  const selections = {};
  const groupEls = {};
  const validationMsg = document.createElement("div");
  validationMsg.className = "tap-validation-msg hidden";

  const clearValidationIfReady = () => {
    const remaining = tapControls.filter((c) => !selections[c.field]);
    if (remaining.length === 0) {
      validationMsg.textContent = "";
      validationMsg.classList.add("hidden");
    }
  };

  tapControls.forEach((ctrl) => {
    const group = document.createElement("div");
    group.className = "tap-group";
    groupEls[ctrl.field] = group;

    const label = document.createElement("div");
    label.className = "tap-group-label";
    label.textContent = ctrl.label;
    group.appendChild(label);

    const chipsRow = document.createElement("div");
    chipsRow.className = "tap-chips";

    const chipButtons = [];
    ctrl.options.forEach((opt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tap-chip";
      btn.textContent = opt.label;
      btn.addEventListener("click", () => {
        if (tapControls.length === 1 && ctrl.input_type === "chips") {
          card.remove();
          sendMessage(`${ctrl.label}: ${opt.value}`);
          return;
        }
        chipButtons.forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        selections[ctrl.field] = opt.value;
        group.classList.remove("tap-group-missing");
        clearValidationIfReady();
      });
      chipButtons.push(btn);
      chipsRow.appendChild(btn);
    });

    if (ctrl.input_type === "date") {
      const dateInput = document.createElement("input");
      dateInput.type = "date";
      dateInput.className = "tap-date-input";
      if (ctrl.min_date) dateInput.min = ctrl.min_date;
      dateInput.addEventListener("change", () => {
        chipButtons.forEach((b) => b.classList.remove("selected"));
        if (dateInput.value) {
          selections[ctrl.field] = dateInput.value;
          group.classList.remove("tap-group-missing");
          clearValidationIfReady();
        }
      });
      chipsRow.appendChild(dateInput);
    }

    group.appendChild(chipsRow);
    card.appendChild(group);
  });

  if (tapControls.length > 1 || tapControls[0].input_type === "date") {
    card.appendChild(validationMsg);
    const submitRow = document.createElement("div");
    submitRow.className = "tap-submit-row";
    const applyBtn = document.createElement("button");
    applyBtn.type = "button";
    applyBtn.className = "btn-primary";
    applyBtn.textContent = intent === "hotel_booking" ? "Search Hotels" : "Search Flights";
    applyBtn.addEventListener("click", () => {
      const missingCtrls = tapControls.filter((ctrl) => !selections[ctrl.field]);
      tapControls.forEach((ctrl) => {
        if (!selections[ctrl.field]) {
          groupEls[ctrl.field].classList.add("tap-group-missing");
        } else {
          groupEls[ctrl.field].classList.remove("tap-group-missing");
        }
      });
      if (missingCtrls.length > 0) {
        validationMsg.textContent = `Please select: ${missingCtrls.map((c) => c.label).join(", ")}`;
        validationMsg.classList.remove("hidden");
        return;
      }
      const parts = tapControls.map((ctrl) => `${ctrl.label}: ${selections[ctrl.field]}`);
      card.remove();
      sendMessage(parts.join(", "));
    });
    submitRow.appendChild(applyBtn);
    card.appendChild(submitRow);
  }

  wrapper.appendChild(card);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderWebSources(wrapper, webSources) {
  if (!webSources || webSources.length === 0) return;
  const srcBox = document.createElement("div");
  srcBox.className = "web-sources";
  const heading = document.createElement("strong");
  heading.textContent = "Web Search References:";
  srcBox.appendChild(heading);

  webSources.forEach((src) => {
    if (src.url && (src.url.startsWith("https://") || src.url.startsWith("http://"))) {
      const link = document.createElement("a");
      link.href = src.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = src.title || src.url;
      srcBox.appendChild(link);
    }
  });
  if (srcBox.children.length > 1) {
    wrapper.appendChild(srcBox);
  }
}

function renderHotelCards(wrapper, hotels, webSources) {
  if (!hotels || hotels.length === 0) return;

  const list = document.createElement("div");
  list.className = "flight-list hotel-selection-list";

  hotels.forEach((hotel) => {
    const card = document.createElement("div");
    card.className = "flight-card";

    const header = document.createElement("div");
    header.className = "flight-header";

    const title = document.createElement("span");
    title.className = "flight-title";
    title.textContent = `${hotel.name} · ★ ${hotel.rating}`;

    const price = document.createElement("span");
    price.className = "flight-price";
    price.textContent = hotel.price_display;

    header.appendChild(title);
    header.appendChild(price);

    const meta = document.createElement("div");
    meta.className = "flight-meta";

    const info = document.createElement("span");
    const amenities = (hotel.amenities || []).slice(0, 3).join(" · ");
    info.textContent = `${hotel.area} · ${amenities}`;

    const tag = document.createElement("span");
    tag.className = "flight-tag";
    tag.textContent = hotel.tag;

    meta.appendChild(info);
    meta.appendChild(tag);

    const actions = document.createElement("div");
    actions.className = "hotel-actions";

    if (hotel.url && (hotel.url.startsWith("https://") || hotel.url.startsWith("http://"))) {
      const link = document.createElement("a");
      link.href = hotel.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "hotel-link";
      link.textContent = "View Hotel ↗";
      actions.appendChild(link);
    }

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "btn-primary";
    selectBtn.textContent = "Select Hotel";
    selectBtn.addEventListener("click", () => {
      list.remove();
      sendMessage(hotel.hotel_id);
    });
    actions.appendChild(selectBtn);

    card.appendChild(header);
    card.appendChild(meta);
    card.appendChild(actions);
    list.appendChild(card);
  });

  wrapper.appendChild(list);
  renderWebSources(wrapper, webSources);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderClinicalCards(wrapper, clinicalOptions, webSources) {
  if (!clinicalOptions || clinicalOptions.length === 0) return;

  const list = document.createElement("div");
  list.className = "flight-list";

  clinicalOptions.forEach((doc) => {
    const hasSafeUrl =
      doc.url && (doc.url.startsWith("https://") || doc.url.startsWith("http://"));
    const card = document.createElement(hasSafeUrl ? "a" : "div");
    card.className = "flight-card";
    if (hasSafeUrl) {
      card.href = doc.url;
      card.target = "_blank";
      card.rel = "noopener noreferrer";
    }

    const header = document.createElement("div");
    header.className = "flight-header";

    const title = document.createElement("span");
    title.className = "flight-title";
    title.textContent = `${doc.doctor_name} · ${doc.hospital_name}`;

    const fee = document.createElement("span");
    fee.className = "flight-price";
    fee.textContent = `${doc.consultation_fee} · ★ ${doc.rating}`;

    header.appendChild(title);
    header.appendChild(fee);

    const meta = document.createElement("div");
    meta.className = "flight-meta";

    const info = document.createElement("span");
    const slotsText = (doc.available_slots || []).join(", ");
    info.textContent = `For ${doc.disease_focus} · Slots: ${slotsText}`;

    const tag = document.createElement("span");
    tag.className = "flight-tag";
    tag.textContent = `${doc.tag} · View on ${doc.source_name || "Site"} ↗`;

    meta.appendChild(info);
    meta.appendChild(tag);

    card.appendChild(header);
    card.appendChild(meta);
    list.appendChild(card);
  });

  wrapper.appendChild(list);
  renderWebSources(wrapper, webSources);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderFlightCards(wrapper, flights, webSources) {
  if (!flights || flights.length === 0) return;

  const list = document.createElement("div");
  list.className = "flight-list hotel-selection-list";

  flights.forEach((flight) => {
    const hasSafeUrl =
      flight.url && (flight.url.startsWith("https://") || flight.url.startsWith("http://"));
    const card = document.createElement(hasSafeUrl ? "a" : "div");
    card.className = "flight-card";
    if (hasSafeUrl) {
      card.href = flight.url;
      card.target = "_blank";
      card.rel = "noopener noreferrer";
    }

    const header = document.createElement("div");
    header.className = "flight-header";

    const title = document.createElement("span");
    title.className = "flight-title";
    title.textContent = `${flight.airline} · ${flight.flight_id}`;

    const price = document.createElement("span");
    price.className = "flight-price";
    price.textContent = flight.price_display;

    header.appendChild(title);
    header.appendChild(price);

    const meta = document.createElement("div");
    meta.className = "flight-meta";

    const timing = document.createElement("span");
    const routePrefix = flight.route ? `${flight.route} · ` : "";
    timing.textContent = `${routePrefix}${flight.departure_time} → ${flight.arrival_time} · ${flight.duration_display} · ${flight.stops}`;

    const tag = document.createElement("span");
    tag.className = "flight-tag";
    tag.textContent = `${flight.tag} · Book on ${flight.source_name || "Site"} ↗`;

    meta.appendChild(timing);
    meta.appendChild(tag);

    card.appendChild(header);
    card.appendChild(meta);

    list.appendChild(card);
  });

  wrapper.appendChild(list);
  renderWebSources(wrapper, webSources);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderClinicalCards(wrapper, clinicalOptions, webSources) {
  if (!clinicalOptions || clinicalOptions.length === 0) return;

  const list = document.createElement("div");
  list.className = "flight-list";

  clinicalOptions.forEach((doc) => {
    const hasSafeUrl =
      doc.url && (doc.url.startsWith("https://") || doc.url.startsWith("http://"));
    const card = document.createElement(hasSafeUrl ? "a" : "div");
    card.className = "flight-card";
    if (hasSafeUrl) {
      card.href = doc.url;
      card.target = "_blank";
      card.rel = "noopener noreferrer";
    }

    const header = document.createElement("div");
    header.className = "flight-header";

    const title = document.createElement("span");
    title.className = "flight-title";
    title.textContent = `${doc.doctor_name} · ${doc.hospital_name}`;

    const fee = document.createElement("span");
    fee.className = "flight-price";
    fee.textContent = `${doc.consultation_fee} · ★ ${doc.rating}`;

    header.appendChild(title);
    header.appendChild(fee);

    const meta = document.createElement("div");
    meta.className = "flight-meta";

    const info = document.createElement("span");
    const slotsText = (doc.available_slots || []).join(", ");
    info.textContent = `For ${doc.disease_focus} · Slots: ${slotsText}`;

    const tag = document.createElement("span");
    tag.className = "flight-tag";
    tag.textContent = `${doc.tag} · View on ${doc.source_name || "Site"} ↗`;

    meta.appendChild(info);
    meta.appendChild(tag);

    card.appendChild(header);
    card.appendChild(meta);
    list.appendChild(card);
  });

  wrapper.appendChild(list);
  renderWebSources(wrapper, webSources);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderQuickReplies(options) {
  quickRepliesEl.innerHTML = "";
  if (!options || options.length === 0) {
    quickRepliesEl.classList.add("hidden");
    return;
  }
  options.forEach((opt) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.textContent = opt.label;
    btn.addEventListener("click", () => sendMessage(opt.value || opt.label));
    quickRepliesEl.appendChild(btn);
  });
  quickRepliesEl.classList.remove("hidden");
}

function updateInspector(data) {
  threadIdDisplay.textContent = data.thread_id || "new";

  const status = data.booking_status || "collecting";
  statusBadge.textContent = status;
  statusBadge.className = "badge " + (
    status === "completed" ? "badge-success" :
    status === "awaiting_confirmation" || status === "selecting_flight" || status === "selecting_hotel" ? "badge-warning" :
    status === "cancelled" ? "badge-danger" :
    "badge-neutral"
  );

  intentBadge.textContent = data.intent_display || data.intent || "None";

  slotsList.innerHTML = "";
  const entries = Object.entries(data.slots || {});
  if (entries.length === 0) {
    const note = document.createElement("p");
    note.className = "empty-note";
    note.textContent = "No slots collected yet.";
    slotsList.appendChild(note);
  } else {
    entries.forEach(([key, value]) => {
      const row = document.createElement("div");
      row.className = "slot-item";
      const kSpan = document.createElement("span");
      kSpan.className = "slot-key";
      kSpan.textContent = key.replace(/_/g, " ");
      const vSpan = document.createElement("span");
      vSpan.className = "slot-val";
      vSpan.textContent = String(value);
      row.appendChild(kSpan);
      row.appendChild(vSpan);
      slotsList.appendChild(row);
    });
  }

  missingSlotsEl.innerHTML = "";
  const missing = data.missing_slots || [];
  if (missing.length === 0) {
    const note = document.createElement("p");
    note.className = "empty-note";
    note.textContent = "None";
    missingSlotsEl.appendChild(note);
  } else {
    missing.forEach((field) => {
      const chip = document.createElement("span");
      chip.className = "missing-chip";
      chip.textContent = field.replace(/_/g, " ");
      missingSlotsEl.appendChild(chip);
    });
  }

  toolsUsedEl.innerHTML = "";
  const tools = data.tools_used || [];
  if (tools.length === 0) {
    const note = document.createElement("p");
    note.className = "empty-note";
    note.textContent = "None yet";
    toolsUsedEl.appendChild(note);
  } else {
    tools.forEach((toolName) => {
      const chip = document.createElement("span");
      chip.className = "tool-chip";
      chip.textContent = toolName;
      toolsUsedEl.appendChild(chip);
    });
  }

  if (data.booking_result && (data.booking_result.confirmation_id || data.booking_result.summary)) {
    confirmationIdEl.textContent = data.booking_result.confirmation_id || "Live Tool Result";
    confirmationSummaryEl.textContent = data.booking_result.summary || "";
    bookingResultCard.classList.remove("hidden");
  } else {
    bookingResultCard.classList.add("hidden");
  }
}

async function sendMessage(text) {
  const trimmed = text.trim();
  if (!trimmed) return;

  starterPromptsEl.classList.add("hidden");
  renderQuickReplies([]);
  document.querySelectorAll(".tap-card, .hotel-selection-list").forEach((el) => el.remove());
  appendMessage("user", trimmed);
  messageInput.value = "";
  sendBtn.disabled = true;

  const loadingBubble = appendMessage("agent", "Thinking...");

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: currentThreadId,
        user_id: currentUserId,
        message: trimmed,
      }),
    });
    const data = await resp.json();
    loadingBubble.remove();

    if (!resp.ok) {
      appendMessage("agent error", data.error || "Request failed.");
      return;
    }

    saveThreadId(data.thread_id);
    const msgWrapper = appendMessage("agent", data.reply);
    renderTapControls(msgWrapper, data.tap_controls || [], data.intent);
    renderFlightCards(msgWrapper, data.flights || [], data.web_sources || []);
    renderHotelCards(msgWrapper, data.hotels || [], data.web_sources || []);
    renderClinicalCards(msgWrapper, data.clinical_options || [], data.web_sources || []);
    renderQuickReplies(data.options || []);
    updateInspector(data);
    refreshSidebarHistory();
  } catch (err) {
    loadingBubble.remove();
    appendMessage("agent error", `Network error: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
    messageInput.focus();
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(messageInput.value);
});

document.querySelectorAll(".starter-chip").forEach((btn) => {
  btn.addEventListener("click", () => sendMessage(btn.dataset.text || btn.textContent));
});

resetBtn.addEventListener("click", async () => {
  const resp = await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: currentUserId }),
  });
  const data = await resp.json();
  saveThreadId(data.thread_id);

  messagesEl.innerHTML = "";
  appendMessage(
    "agent",
    "Started a fresh conversation. Say hi, check the weather, or tell me what you'd like to book."
  );
  starterPromptsEl.classList.remove("hidden");
  renderQuickReplies([]);
  updateInspector({
    thread_id: currentThreadId,
    booking_status: "ready",
    intent: null,
    slots: {},
    missing_slots: [],
    tools_used: [],
    booking_result: null,
  });
  refreshSidebarHistory();
});

async function refreshSidebarHistory() {
  if (!savedBookingsList || !savedThreadsList) return;
  try {
    const [bookingsResp, threadsResp] = await Promise.all([
      fetch(`/api/bookings?user_id=${encodeURIComponent(currentUserId)}&limit=10`),
      fetch(`/api/threads?user_id=${encodeURIComponent(currentUserId)}&limit=10`),
    ]);
    if (bookingsResp.ok) {
      const { bookings = [] } = await bookingsResp.json();
      savedBookingsList.innerHTML = "";
      if (bookings.length === 0) {
        const note = document.createElement("p");
        note.className = "empty-note";
        note.textContent = "No saved bookings yet.";
        savedBookingsList.appendChild(note);
      } else {
        bookings.forEach((b) => {
          const item = document.createElement("div");
          item.className = "history-item";
          const head = document.createElement("div");
          head.className = "history-item-head";
          const dom = document.createElement("span");
          dom.textContent = b.domain;
          const cid = document.createElement("span");
          cid.className = "history-item-id";
          cid.textContent = b.confirmation_id;
          head.appendChild(dom);
          head.appendChild(cid);
          const sub = document.createElement("div");
          sub.className = "history-item-sub";
          sub.textContent = b.summary;
          item.appendChild(head);
          item.appendChild(sub);
          savedBookingsList.appendChild(item);
        });
      }
    }

    if (threadsResp.ok) {
      const { threads = [] } = await threadsResp.json();
      savedThreadsList.innerHTML = "";
      if (threads.length === 0) {
        const note = document.createElement("p");
        note.className = "empty-note";
        note.textContent = "No saved threads yet.";
        savedThreadsList.appendChild(note);
      } else {
        threads.forEach((t) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "history-item clickable";
          const head = document.createElement("div");
          head.className = "history-item-head";
          const title = document.createElement("span");
          title.textContent = t.intent ? t.intent.replace(/_/g, " ") : "conversation";
          const st = document.createElement("span");
          st.className = "history-item-id";
          st.textContent = t.booking_status || "active";
          head.appendChild(title);
          head.appendChild(st);
          const sub = document.createElement("div");
          sub.className = "history-item-sub";
          sub.textContent = `${t.thread_id} · ${(t.last_message || "").slice(0, 60)}`;
          btn.appendChild(head);
          btn.appendChild(sub);
          btn.addEventListener("click", () => loadThread(t.thread_id));
          savedThreadsList.appendChild(btn);
        });
      }
    }
  } catch {
    // Non-fatal UI refresh error
  }
}

async function loadThread(threadId) {
  if (!threadId) return;
  try {
    const resp = await fetch(`/api/threads/${encodeURIComponent(threadId)}`);
    if (!resp.ok) return;
    const data = await resp.json();
    const thread = data.thread;
    const msgs = data.messages || [];
    if (msgs.length === 0) return;

    saveThreadId(thread.thread_id);
    messagesEl.innerHTML = "";
    starterPromptsEl.classList.add("hidden");

    let lastWrapper = null;
    msgs.forEach((m, idx) => {
      const w = appendMessage(m.role === "user" ? "user" : "agent", m.content);
      if (m.role !== "user" && idx === msgs.length - 1) {
        lastWrapper = w;
        const meta = m.metadata || {};
        renderTapControls(w, meta.tap_controls || [], meta.intent || thread.intent);
        renderFlightCards(w, meta.flights || [], meta.web_sources || []);
        renderHotelCards(w, meta.hotels || [], meta.web_sources || []);
        renderClinicalCards(w, meta.clinical_options || [], meta.web_sources || []);
      }
    });
    renderQuickReplies(data.options || []);
    const latestBooking = (data.bookings || [])[0] || null;
    updateInspector({
      thread_id: thread.thread_id,
      booking_status: thread.booking_status,
      intent: thread.intent,
      intent_display: thread.intent_display,
      slots: thread.slots || {},
      missing_slots: thread.missing_slots || [],
      tools_used: thread.tools_used || [],
      booking_result: latestBooking,
    });
  } catch {
    // Ignore restore failure
  }
}

(async () => {
  if (currentThreadId) {
    await loadThread(currentThreadId);
  }
  await refreshSidebarHistory();
})();
