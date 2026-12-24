const labels = {
  queued: 'Queued',
  running: 'In progress',
  blocked: 'Blocked',
  review: 'In review',
  verified: 'Verified',
};
const table = document.getElementById('assignments');
const connection = document.getElementById('connection');
let lastState;
let refreshing = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function cell(label, className) {
  const node = element('td', undefined, className);
  node.dataset.label = label;
  return node;
}

function assignment(task) {
  const row = element('tr');
  const owner = cell('Assignment', 'assignment');
  owner.append(element('strong', task.title), element('span', task.owner, 'owner'));

  const status = cell('Status', 'status-cell');
  const badge = element('span', labels[task.status] || task.status, 'badge');
  badge.dataset.status = task.status;
  status.append(badge);

  const progress = cell('Latest progress');
  if (task.detail) progress.append(element('p', task.detail));
  if (task.result) progress.append(element('p', task.result, 'result'));
  if (task.updated_at) {
    const date = new Date(task.updated_at);
    const time = element('time', date.toLocaleString([], {
      month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
    }));
    time.dateTime = task.updated_at;
    progress.append(time);
  }

  const blocker = cell('Blocker', task.blocker ? 'blocker' : 'clear');
  blocker.textContent = task.blocker || 'None';
  row.append(owner, status, progress, blocker);
  return row;
}

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    const response = await fetch('/api/state', {cache: 'no-store'});
    if (!response.ok) throw new Error('Could not load assignments');
    const {tasks} = await response.json();
    const state = JSON.stringify(tasks);
    if (state !== lastState) {
      if (tasks.length) {
        table.replaceChildren(...tasks.map(assignment));
      } else {
        const row = element('tr');
        const empty = element('td', 'No assignments yet.');
        empty.colSpan = 4;
        row.append(empty);
        table.replaceChildren(row);
      }
      lastState = state;
    }
    connection.textContent = 'Live updates';
    connection.classList.add('online');
  } catch (error) {
    connection.textContent = 'Updates unavailable';
    connection.classList.remove('online');
    console.error(error);
  } finally {
    refreshing = false;
  }
}

refresh();
setInterval(refresh, 2500);
