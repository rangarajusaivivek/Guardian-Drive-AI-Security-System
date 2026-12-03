"use strict";
const form = document.getElementById("login-form");
const err = document.getElementById("login-error");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  err.hidden = true;
  const btn = form.querySelector("button");
  btn.disabled = true;
  try {
    const res = await fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password: document.getElementById("password").value }),
      credentials: "same-origin",
    });
    if (res.ok) {
      window.location.replace("/");
      return;
    }
    const data = await res.json().catch(() => ({}));
    err.textContent = data.detail || "Sign-in failed";
    err.hidden = false;
  } catch (_) {
    err.textContent = "Cannot reach the robot";
    err.hidden = false;
  } finally {
    btn.disabled = false;
  }
});
