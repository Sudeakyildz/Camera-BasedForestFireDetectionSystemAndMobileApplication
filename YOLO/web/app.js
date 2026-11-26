const statusEl = document.getElementById('status');
const notifyBtn = document.getElementById('notify');
const ackBtn = document.getElementById('ack');

function permission() {
  if (!('Notification' in window)) return;
  if (Notification.permission === 'granted') return;
  Notification.requestPermission();
}

notifyBtn.addEventListener('click', permission);

const es = new EventSource('/events');
es.onmessage = (e) => {
  try {
    const data = JSON.parse(e.data);
    if (data.type === 'fire_detected') {
      const agreed = data.agreed ?? data.count ?? 0;
      const solo = data.solo ?? 0;
      statusEl.textContent = `Durum: Yangın tespiti (Agreed: ${agreed}, Solo: ${solo})`;
      if ('Notification' in window && Notification.permission === 'granted') {
        new Notification('Yangın Tespiti', { body: `Agreed: ${agreed}, Solo: ${solo}` });
      }
    }
  } catch (err) {}
};

es.onerror = () => {
  statusEl.textContent = 'Durum: Bağlantı hatası';
};

ackBtn.addEventListener('click', async () => {
  try {
    const r = await fetch('/ack', { method: 'POST' });
    if (r.ok) statusEl.textContent = 'Durum: Olay doğrulandı';
  } catch (e) {}
});

async function loadConfig() {
  try {
    const r = await fetch('/config');
    const cfg = await r.json();
    document.getElementById('world_conf').value = cfg.world_conf ?? '';
    document.getElementById('agree_iou').value = cfg.agree_iou ?? '';
    document.getElementById('min_area').value = cfg.min_area ?? '';
    document.getElementById('stable_frames').value = cfg.stable_frames ?? '';
    document.getElementById('min_color_ratio').value = cfg.min_color_ratio ?? '';
    document.getElementById('min_alarm_interval').value = cfg.min_alarm_interval ?? '';
    if (document.getElementById('solo_conf')) {
      document.getElementById('solo_conf').value = cfg.solo_conf ?? '';
    }
  } catch (e) {}
}

async function saveConfig() {
  const payload = {
    world_conf: parseFloat(document.getElementById('world_conf').value),
    agree_iou: parseFloat(document.getElementById('agree_iou').value),
    min_area: parseInt(document.getElementById('min_area').value, 10),
    stable_frames: parseInt(document.getElementById('stable_frames').value, 10),
    min_color_ratio: parseFloat(document.getElementById('min_color_ratio').value),
    min_alarm_interval: parseFloat(document.getElementById('min_alarm_interval').value),
    solo_conf: parseFloat(document.getElementById('solo_conf').value),
  };
  try {
    const r = await fetch('/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    if (r.ok) {
      statusEl.textContent = 'Durum: Ayarlar güncellendi';
    }
  } catch (e) {}
}

document.getElementById('save_cfg').addEventListener('click', saveConfig);
window.addEventListener('load', () => {
  loadConfig();
  permission();
});
