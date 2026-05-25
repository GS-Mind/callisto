const views = {
  overview: ["安全概览", "查看本机智能体行为审计与风险拦截状态"],
  project: ["项目新建", "创建本地防护项目并选择运行模式"],
  policy: ["防护配置", "查看当前启用的本地防护策略"],
  audit: ["行为审计", "对候选工具调用进行本地风险检测"],
  alerts: ["风险告警", "查看已记录的高危操作与审计证据"],
  reports: ["报表导出", "导出本地 JSON 报表用于归档审计"],
};

function $(id) { return document.getElementById(id); }

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function switchView(name) {
  document.querySelectorAll(".nav").forEach(btn => btn.classList.toggle("active", btn.dataset.view === name));
  document.querySelectorAll(".view").forEach(view => view.classList.toggle("active", view.id === name));
  $("view-title").textContent = views[name][0];
  $("view-subtitle").textContent = views[name][1];
}

function renderAlerts(alerts, targetId) {
  const target = $(targetId);
  if (!alerts.length) {
    target.className = "list empty";
    target.textContent = "暂无风险告警";
    return;
  }
  target.className = "list";
  target.innerHTML = alerts.slice().reverse().map(a => `
    <div class="item risk-${a.risk_level}">
      <strong>${a.risk_level} / ${a.attack_type}</strong>
      <small>${a.source_module || "CALLISTO"} · score=${Number(a.score || 0).toFixed(2)} · session=${a.session_id || "-"}</small>
      <p>${a.explanation || "已触发安全策略"}</p>
    </div>
  `).join("");
}

function renderProjects(projects) {
  const target = $("project-list");
  if (!projects.length) {
    target.className = "list empty";
    target.textContent = "暂无项目";
    return;
  }
  target.className = "list";
  target.innerHTML = projects.slice().reverse().map(p => `
    <div class="item">
      <strong>${p.name}</strong>
      <small>${p.agent_id} · ${p.mode} · ${new Date(p.created_at * 1000).toLocaleString()}</small>
    </div>
  `).join("");
}

async function refresh() {
  const [status, projects, alerts] = await Promise.all([
    api("/api/status"),
    api("/api/projects"),
    api("/api/alerts"),
  ]);
  $("runtime-status").textContent = "本地服务运行中";
  $("m-projects").textContent = status.project_count;
  $("m-alerts").textContent = status.alert_count;
  $("m-breaker").textContent = status.circuit_breaker;
  $("m-uptime").textContent = `${status.uptime_seconds}s`;
  renderProjects(projects.projects || []);
  renderAlerts(alerts.alerts || [], "alert-list");
  renderAlerts((alerts.alerts || []).slice(-5), "recent-alerts");
}

document.querySelectorAll(".nav").forEach(btn => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});
document.querySelectorAll("[data-goto]").forEach(btn => {
  btn.addEventListener("click", () => switchView(btn.dataset.goto));
});

$("refresh").addEventListener("click", refresh);
$("reload-alerts").addEventListener("click", refresh);

$("create-project").addEventListener("click", async () => {
  await api("/api/projects", {
    method: "POST",
    body: JSON.stringify({
      name: $("project-name").value,
      agent_id: $("agent-id").value,
      mode: $("project-mode").value,
    }),
  });
  await refresh();
});

$("run-audit").addEventListener("click", async () => {
  try {
    const events = JSON.parse($("events-json").value);
    const result = await api("/api/analyze", {
      method: "POST",
      body: JSON.stringify({
        session_id: $("session-id").value,
        agent_id: $("agent-id").value,
        events,
      }),
    });
    $("audit-output").textContent = JSON.stringify(result, null, 2);
    await refresh();
  } catch (err) {
    $("audit-output").textContent = `审计失败：${err.message}`;
  }
});

$("export-report").addEventListener("click", async () => {
  const report = await api("/api/export/report");
  $("report-output").textContent = JSON.stringify(report, null, 2);
});

refresh().catch(err => {
  $("runtime-status").textContent = `服务异常：${err.message}`;
});
