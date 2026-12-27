  const planUrl = "{{ url_for('chatgpt_settings') }}";
  const planStatus = document.getElementById("plan-status");
  const planRefresh = document.getElementById("plan-models");
  const planDisconnect = document.getElementById("plan-disconnect");
  async function planRequest(action) {
    try {
      const result = await json(planUrl, action ? {action} : undefined);
      if (result.url) {
        window.location.assign(result.url);
        return;
      }
      planModels = result.models;
      planRefresh.hidden = planDisconnect.hidden = !result.connected;
      planStatus.textContent = result.connected ?
        (planModels.length ? "Connected. Choose ChatGPT in the profiles below." : "Connected. Refresh models to finish setup.") :
        "Signed out. Connect from the dashboard at http://127.0.0.1 using a local port or SSH tunnel.";
      if (result.revoked === false) planStatus.textContent = "Signed out locally. Confirm revocation in ChatGPT settings.";
      for (const refresh of modelViews) refresh();
    } catch (e) { planStatus.textContent = e.message; }
  }
  document.getElementById("plan-connect").onclick = () => {
    if (!confirm("Continue to ChatGPT? Save any profile edits first. Everyone using these profiles will draw on the connected plan.")) return;
    planRequest("connect");
  };
  planRefresh.onclick = () => planRequest("models");
  planDisconnect.onclick = () => {
    if (confirm("Sign out for this installation? All ChatGPT profiles will stop working.")) planRequest("disconnect");
  };
  await planRequest();
  if (location.hash.startsWith("#chatgpt-")) {
    if (location.hash === "#chatgpt-welcome") document.getElementById("plan-welcome").showModal();
    if (location.hash === "#chatgpt-error") planStatus.textContent = "Sign-in failed or cancelled. Check your plan permissions and try again.";
    history.replaceState(null, "", location.pathname);
  }
