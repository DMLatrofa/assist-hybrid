  const planUrl = "{{ url_for('chatgpt_settings') }}";
  const planStatus = document.getElementById("plan-status");
  const planConnect = document.getElementById("plan-connect");
  const planRefresh = document.getElementById("plan-models");
  const planDisconnect = document.getElementById("plan-disconnect");
  const planResume = document.getElementById("plan-resume");
  let planState;
  function showPlanStatus(result) {
    planState = result.state;
    planModels = result.models;
    planConnect.textContent = planState === "consent-required" ?
      "Enable ChatGPT plan usage" : "Continue with ChatGPT";
    planConnect.hidden = planState === "usage-limit";
    planRefresh.hidden = planState !== "connected";
    planDisconnect.hidden = !(result.connected || planState === "consent-required");
    planResume.hidden = planState !== "usage-limit";
    const messages = {
      "connected": planModels.length ? "Connected. Choose ChatGPT in the profiles below." : "Connected. Refresh models to finish setup.",
      "consent-required": "Signed in. Enable ChatGPT plan usage to use ChatGPT profiles.",
      "sign-in-required": "Your ChatGPT session expired or was revoked. Sign in again to use ChatGPT profiles.",
      "usage-limit": "This app reached a ChatGPT usage limit. Review Manage usage before resuming.",
      "signed-out": "Signed out. Connect from the dashboard at http://127.0.0.1 using a local port or SSH tunnel."
    };
    planStatus.textContent = result.revoked === false ?
      "Signed out locally. Confirm revocation in ChatGPT settings." : messages[planState];
    for (const refresh of modelViews) refresh();
  }
  async function planRequest(action) {
    try {
      const result = await json(planUrl, action ? {action} : undefined);
      if (result.url) {
        window.location.assign(result.url);
        return;
      }
      showPlanStatus(result);
    } catch (e) {
      if (action === "models") {
        try {
          const current = await json(planUrl);
          showPlanStatus(current);
          if (current.state !== "connected") return;
        } catch { /* Show the original error if status is unavailable. */ }
      }
      planStatus.textContent = e.message;
    }
  }
  planConnect.onclick = () => {
    if (!confirm("Continue to ChatGPT? Save any profile edits first. Everyone using these profiles will draw on the connected plan.")) return;
    planRequest(planState === "consent-required" ? "enable-plan" : "connect");
  };
  planRefresh.onclick = () => planRequest("models");
  planResume.onclick = () => planRequest("resume");
  planDisconnect.onclick = () => {
    if (confirm("Sign out for this installation? All ChatGPT profiles will stop working.")) planRequest("disconnect");
  };
  await planRequest();
  if (location.hash.startsWith("#chatgpt-")) {
    if (location.hash === "#chatgpt-welcome" && planState === "connected") document.getElementById("plan-welcome").showModal();
    if (location.hash === "#chatgpt-error") planStatus.textContent = "Sign-in failed or cancelled. Check your plan permissions and try again.";
    history.replaceState(null, "", location.pathname);
  }
