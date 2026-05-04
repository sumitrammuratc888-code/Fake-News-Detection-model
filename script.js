/**
 * script.js — FakeShield Frontend Logic
 *
 * Handles:
 *  - Word count display
 *  - Sample article injection
 *  - Async fetch to /predict
 *  - Animated result rendering
 *  - Error handling & loading states
 */

'use strict';

// ── DOM References ────────────────────────────────────────────────────────────
const textarea       = document.getElementById('news-input');
const charCountLabel = document.getElementById('char-count-label');
const clearBtn       = document.getElementById('clear-btn');
const sampleRealBtn  = document.getElementById('sample-real-btn');
const sampleFakeBtn  = document.getElementById('sample-fake-btn');
const analyzeBtn     = document.getElementById('analyze-btn');
const resultPanel    = document.getElementById('result-panel');
const resultIcon     = document.getElementById('result-icon');
const resultVerdict  = document.getElementById('result-verdict');
const resultConf     = document.getElementById('result-confidence');
const probRealBar    = document.getElementById('prob-real-bar');
const probFakeBar    = document.getElementById('prob-fake-bar');
const probRealPct    = document.getElementById('prob-real-pct');
const probFakePct    = document.getElementById('prob-fake-pct');
const errorPanel     = document.getElementById('error-panel');
const errorMessage   = document.getElementById('error-message');

// ── Sample Articles ───────────────────────────────────────────────────────────
const SAMPLE_REAL = `NASA has confirmed that the James Webb Space Telescope has successfully \
captured the deepest and sharpest infrared image of the distant universe to date. The image, \
released at a White House briefing by President Biden, shows thousands of galaxies including \
the faintest objects ever observed in the infrared spectrum. This milestone represents over two \
decades of scientific development and international collaboration. Scientists say the new data \
will help them understand the formation of the earliest galaxies in the universe, approximately \
13 billion years ago. The telescope's primary mirror, spanning 6.5 meters, collects light from \
some of the most distant cosmic objects ever imaged. Astronomers across multiple institutions \
praised the achievement as a new chapter in humanity's understanding of the cosmos.`;

const SAMPLE_FAKE = `BREAKING NEWS: Scientists at a secret underground lab have discovered that \
the government has been secretly adding mind-control chemicals to tap water for the past 30 years! \
A whistleblower who escaped from a top-secret facility revealed that every world leader is part \
of an ancient secret society that controls the global banking system. SHARE THIS BEFORE IT GETS \
DELETED! The mainstream media refuses to report this because they are all owned by the same \
10 billionaires who benefit from keeping you asleep. Doctors are being PAID to hide the truth \
about a miraculous herbal cure that eliminates all diseases in 48 hours. Big Pharma executives \
are panicking! Wake up, sheeple — the Deep State is watching every move you make online!`;

// ── Word Counter ──────────────────────────────────────────────────────────────
function updateWordCount() {
  const words = textarea.value.trim().split(/\s+/).filter(Boolean).length;
  charCountLabel.textContent = `${words.toLocaleString()} word${words !== 1 ? 's' : ''}`;
}

textarea.addEventListener('input', updateWordCount);

// ── Clear Button ──────────────────────────────────────────────────────────────
clearBtn.addEventListener('click', () => {
  textarea.value = '';
  updateWordCount();
  hideResult();
  hideError();
  textarea.focus();
});

// ── Sample Buttons ────────────────────────────────────────────────────────────
sampleRealBtn.addEventListener('click', () => {
  textarea.value = SAMPLE_REAL;
  updateWordCount();
  hideResult();
  hideError();
  textarea.focus();
});

sampleFakeBtn.addEventListener('click', () => {
  textarea.value = SAMPLE_FAKE;
  updateWordCount();
  hideResult();
  hideError();
  textarea.focus();
});

// ── Analyze Button ────────────────────────────────────────────────────────────
analyzeBtn.addEventListener('click', analyzeArticle);

// Allow Ctrl+Enter to submit
textarea.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    analyzeArticle();
  }
});

async function analyzeArticle() {
  const text = textarea.value.trim();

  // Basic client-side validation
  if (!text) {
    showError('Please paste a news article before analyzing.');
    return;
  }
  if (text.split(/\s+/).filter(Boolean).length < 5) {
    showError('Please enter at least 5 words for a meaningful prediction.');
    return;
  }

  // Set loading state
  setLoading(true);
  hideResult();
  hideError();

  try {
    const response = await fetch('/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ text }),
    });

    const data = await response.json();

    if (!response.ok) {
      showError(data.error || `Server error (${response.status}). Please try again.`);
      return;
    }

    if (data.error) {
      showError(data.error);
      return;
    }

    // Render result
    showResult(data);

  } catch (networkErr) {
    console.error('Network error:', networkErr);
    showError('Could not reach the server. Make sure the Flask app is running.');
  } finally {
    setLoading(false);
  }
}

// ── Result Rendering ──────────────────────────────────────────────────────────
function showResult(data) {
  const isFake = data.label === 'Fake';

  // Classes
  resultPanel.classList.remove('result-fake', 'result-real');
  resultPanel.classList.add(isFake ? 'result-fake' : 'result-real');

  // Icon
  resultIcon.textContent = isFake ? '🚨' : '✅';

  // Verdict
  resultVerdict.textContent = isFake ? 'Fake News Detected!' : 'Looks Like Real News';

  // Confidence description
  const confLevel = data.confidence >= 90
    ? 'Very High Confidence'
    : data.confidence >= 75
      ? 'High Confidence'
      : data.confidence >= 60
        ? 'Moderate Confidence'
        : 'Low Confidence';

  resultConf.textContent =
    `${confLevel} · ${data.confidence}% probability of being ${data.label}`;

  // Show panel first (zero-width bars)
  probRealBar.style.width = '0%';
  probFakeBar.style.width = '0%';
  probRealPct.textContent = '0%';
  probFakePct.textContent = '0%';

  resultPanel.hidden = false;

  // Animate bars in next frame for smooth transition
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      probRealBar.style.width = `${data.real_prob}%`;
      probFakeBar.style.width = `${data.fake_prob}%`;
      probRealPct.textContent = `${data.real_prob}%`;
      probFakePct.textContent = `${data.fake_prob}%`;
    });
  });

  // Scroll result into view smoothly
  resultPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function hideResult() {
  resultPanel.hidden = true;
  resultPanel.classList.remove('result-fake', 'result-real');
}

// ── Error Rendering ───────────────────────────────────────────────────────────
function showError(msg) {
  errorMessage.textContent = msg;
  errorPanel.hidden = false;
}

function hideError() {
  errorPanel.hidden = true;
}

// ── Loading State ─────────────────────────────────────────────────────────────
function setLoading(isLoading) {
  analyzeBtn.disabled = isLoading;
  if (isLoading) {
    analyzeBtn.classList.add('loading');
  } else {
    analyzeBtn.classList.remove('loading');
  }
}

// ── Smooth scroll for nav links ───────────────────────────────────────────────
document.querySelectorAll('a[href^="#"]').forEach((anchor) => {
  anchor.addEventListener('click', function (e) {
    const target = document.querySelector(this.getAttribute('href'));
    if (target) {
      e.preventDefault();
      target.scrollIntoView({ behavior: 'smooth' });
    }
  });
});

// ── Initial word count ────────────────────────────────────────────────────────
updateWordCount();
