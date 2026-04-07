/**
 * 🧠 RAG Agent - Frontend Controller
 * WebSocket + UI Management
 */

/**
 * 📝 MarkdownToHTML - Conversor leve para formatação no navegador
 * Suporta: headers, bold, italic, lists, code, line breaks
 */
class MarkdownFormatter {

  /**
   * Converte texto markdown para HTML seguro
   * @param {string} text - Texto com markdown
   * @returns {string} - HTML formatado
   */
  static toHTML(text) {
    if (!text) return '';

    // 1. Escape HTML básico (prevenir XSS)
    let html = text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');

    // 2. Code blocks ```code```
    html = html.replace(/```(\w*)\n?([\s\S]*?)```/g, (match, lang, code) => {
      return `<pre class="code-block"><code class="language-${lang || 'text'}">${code.trim()}</code></pre>`;
    });

    // 3. Inline code `code`
    html = html.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');

    // 4. Headers ###, ##, #
    html = html.replace(/^###\s+(.+)$/gm, '<h3 class="md-header">$1</h3>');
    html = html.replace(/^##\s+(.+)$/gm, '<h2 class="md-header">$1</h2>');
    html = html.replace(/^#\s+(.+)$/gm, '<h1 class="md-header">$1</h1>');

    // 5. Bold **text** ou __text__
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/__([^_]+)__/g, '<strong>$1</strong>');

    // 6. Italic *text* ou _text_
    html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    html = html.replace(/_([^_]+)_/g, '<em>$1</em>');

    // 7. Strikethrough ~~text~~
    html = html.replace(/~~([^~]+)~~/g, '<del>$1</del>');

    // 8. Unordered lists (- ou *)
    html = html.replace(/^[\-\*]\s+(.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>\n?)+/g, '<ul class="md-list">$&</ul>');

    // 9. Ordered lists (1. 2. 3.)
    html = html.replace(/^\d+\.\s+(.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>\n?)+/g, (match) => {
      // Só converte para <ol> se não estiver já dentro de <ul>
      if (!match.includes('<ul>')) {
        return `<ol class="md-list">${match}</ol>`;
      }
      return match;
    });

    // 10. Line breaks (converte \n em <br> fora de blocos)
    html = html
      .split('\n')
      .map(line => line.trim())
      .filter(line => line && !line.startsWith('<h') && !line.startsWith('<ul') && !line.startsWith('<ol') && !line.startsWith('<li') && !line.startsWith('<pre>') && !line.startsWith('</'))
      .map(line => `<p>${line}</p>`)
      .join('\n');

    // 11. Limpeza: remover <p> vazios ou envolvendo blocos
    html = html.replace(/<p>\s*<(h[1-3]|ul|ol|pre)/g, '<$1');
    html = html.replace(/<(\/h[1-3]|\/ul|\/ol|\/pre)>\s*<\/p>/g, '</$1>');

    return html;
  }

  /**
   * Formata com animação de digitação (typing effect)
   * @param {HTMLElement} element - Elemento para inserir o conteúdo
   * @param {string} markdown - Texto markdown
   * @param {number} speed - Velocidade em ms por caractere
   * @returns {Promise<void>}
   */
  static async typeWriter(element, markdown, speed = 10) {
    const html = this.toHTML(markdown);
    element.innerHTML = html;

    // Opcional: animação fade-in nos elementos
    const items = element.querySelectorAll('p, li, h1, h2, h3');
    items.forEach((item, index) => {
      item.style.opacity = '0';
      item.style.transform = 'translateY(10px)';
      item.style.transition = `opacity 0.3s ease, transform 0.3s ease ${index * 0.05}s`;
      setTimeout(() => {
        item.style.opacity = '1';
        item.style.transform = 'translateY(0)';
      }, 50);
    });
  }
}


class RAGChat {
  constructor() {
    this.ws = null;
    this.sessionId = this.generateSessionId();
    this.isConnecting = false;
    this.isWaiting = false;

    // DOM Elements
    this.elements = {
      chat: document.getElementById('chat-container'),
      input: document.getElementById('user-input'),
      sendBtn: document.getElementById('send-btn'),
      status: document.getElementById('status-text'),
      statusDot: document.querySelector('#connection-status .dot'),
      statusContainer: document.getElementById('connection-status'),
      sourcesPanel: document.getElementById('sources-panel'),
      sourcesList: document.getElementById('sources-list'),
      toggleSources: document.getElementById('toggle-sources'),
      newChatBtn: document.getElementById('new-chat-btn'),
      charCount: document.getElementById('char-count'),
      // Templates
      tplUser: document.getElementById('message-user-template'),
      tplAssistant: document.getElementById('message-assistant-template'),
      tplSource: document.getElementById('source-item-template'),
    };

    this.init();
  }

  generateSessionId() {
    return 'sess_' + Math.random().toString(36).substr(2, 9) + '_' + Date.now();
  }

  init() {
    this.bindEvents();
    this.connectWebSocket();
    this.elements.input.focus();
  }

  bindEvents() {
    // Auto-resize textarea
    this.elements.input.addEventListener('input', (e) => {
      e.target.style.height = 'auto';
      e.target.style.height = Math.min(e.target.scrollHeight, 150) + 'px';
      this.elements.charCount.textContent = `${e.target.value.length}/2000`;
      this.elements.sendBtn.disabled = !e.target.value.trim();
    });

    // Send on Enter (Shift+Enter for newline)
    this.elements.input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        this.sendMessage();
      }
    });

    this.elements.sendBtn.addEventListener('click', () => this.sendMessage());

    // Toggle sources panel
    this.elements.toggleSources.addEventListener('click', () => {
      this.elements.sourcesPanel.classList.toggle('collapsed');
      this.elements.toggleSources.textContent =
        this.elements.sourcesPanel.classList.contains('collapsed') ? '▶' : '▼';
    });

    // New chat
    this.elements.newChatBtn.addEventListener('click', () => {
      if (confirm('Iniciar nova conversa? O histórico atual será perdido.')) {
        this.sessionId = this.generateSessionId();
        this.elements.chat.innerHTML = '';
        this.addSystemMessage('✨ Nova conversa iniciada. Como posso ajudar?');
        this.elements.sourcesList.innerHTML = '';
      }
    });

    // Reconnect on visibility change (mobile)
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && (!this.ws || this.ws.readyState !== WebSocket.OPEN)) {
        this.connectWebSocket();
      }
    });
  }

  connectWebSocket() {
    if (this.isConnecting) return;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;

    this.isConnecting = true;
    this.updateStatus('Conectando...', 'connecting');

    try {
      this.ws = new WebSocket(wsUrl);

      this.ws.onopen = () => {
        this.isConnecting = false;
        this.updateStatus('Conectado', 'connected');
        console.log('🔌 WebSocket conectado');
      };

      this.ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        this.handleMessage(data);
      };

      this.ws.onclose = () => {
        this.isConnecting = false;
        this.updateStatus('Reconectando...', 'error');
        // Auto-reconnect after delay
        setTimeout(() => this.connectWebSocket(), 3000);
      };

      this.ws.onerror = (error) => {
        console.error('❌ WebSocket error:', error);
        this.updateStatus('Erro de conexão', 'error');
      };

    } catch (error) {
      console.error('❌ Falha ao conectar WebSocket:', error);
      this.isConnecting = false;
      this.updateStatus('Falha na conexão', 'error');
    }
  }

  updateStatus(text, state) {
    this.elements.status.textContent = text;
    this.elements.statusContainer.className = `status ${state}`;
  }

  async sendMessage() {
    const message = this.elements.input.value.trim();
    if (!message || this.isWaiting || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return;
    }

    // UI updates
    this.elements.input.value = '';
    this.elements.input.style.height = 'auto';
    this.elements.charCount.textContent = '0/2000';
    this.elements.sendBtn.disabled = true;
    this.isWaiting = true;

    // Add user message
    this.addUserMessage(message);

    // Create assistant message placeholder
    const assistantMsg = this.addAssistantMessage(true); // true = show thinking
    const contentEl = assistantMsg.querySelector('.message-content');
    const sourcesEl = assistantMsg.querySelector('.message-sources');

    let fullResponse = '';

    try {
      // Send via WebSocket
      this.ws.send(JSON.stringify({
        type: 'message',
        session_id: this.sessionId,
        content: message
      }));

      // Responses will be handled in handleMessage()

    } catch (error) {
      console.error('❌ Erro ao enviar mensagem:', error);
      contentEl.textContent = '⚠️ Erro ao enviar. Verifique sua conexão.';
      this.isWaiting = false;
    }
  }

  handleMessage(data) {
    switch (data.type) {
      case 'thinking':
        const thinkingEl = document.querySelector('.message.assistant:last-child .thinking');
        if (thinkingEl) {
          thinkingEl.textContent = `💭 ${data.content}`;
          thinkingEl.style.display = 'inline';
        }
        break;

      case 'token':
        // ✅ CORREÇÃO: Acumula markdown e formata apenas na finalização
        const contentEl = document.querySelector('.message.assistant:last-child .message-content');
        if (contentEl) {
          // Acumula texto bruto (com markdown)
          contentEl._rawContent = (contentEl._rawContent || '') + data.content;

          // Atualiza display com formatação em tempo real (opcional - pode ser pesado)
          // Para performance, formata apenas no 'complete'
          contentEl.textContent = contentEl._rawContent;
          contentEl.classList.add('typing');
          this.scrollToBottom();
        }
        break;

      case 'complete':
        const msg = document.querySelector('.message.assistant:last-child');
        if (msg) {
          const contentEl = msg.querySelector('.message-content');
          const thinkingEl = msg.querySelector('.thinking');

          // Remove indicador de digitação
          contentEl?.classList.remove('typing');
          thinkingEl?.style.setProperty('display', 'none');

          // ✅ CORREÇÃO: Formata markdown para HTML
          if (contentEl && contentEl._rawContent) {
            contentEl.innerHTML = MarkdownFormatter.toHTML(contentEl._rawContent);
            delete contentEl._rawContent; // Limpa cache
          }

          // Show sources if available
          if (data.sources?.length > 0) {
            this.renderSources(data.sources);
            const sourcesEl = msg.querySelector('.message-sources');
            if (sourcesEl) {
              sourcesEl.style.display = 'block';
              const linksEl = msg.querySelector('.sources-links');
              if (linksEl) {
                linksEl.textContent = `${data.sources.length} fonte${data.sources.length > 1 ? 's' : ''}`;
                linksEl.onclick = () => {
                  this.elements.sourcesPanel.classList.remove('collapsed');
                  this.elements.toggleSources.textContent = '▼';
                };
              }
            }
          }
        }

        this.isWaiting = false;
        this.elements.input.focus();
        break;

      case 'error':
        const errorEl = document.querySelector('.message.assistant:last-child .message-content');
        if (errorEl) {
          errorEl.innerHTML = `<span style="color: var(--error)">❌ ${data.content}</span>`;
        }
        this.isWaiting = false;
        break;
    }
  }

  addUserMessage(content) {
    const tpl = this.elements.tplUser.content.cloneNode(true);
    const msg = tpl.querySelector('.message');
    msg.querySelector('.message-content').textContent = content;
    this.elements.chat.appendChild(msg);
    this.scrollToBottom();
    return msg;
  }

  addAssistantMessage(showThinking = false) {
    const tpl = this.elements.tplAssistant.content.cloneNode(true);
    const msg = tpl.querySelector('.message');
    if (showThinking) {
      msg.querySelector('.thinking').style.display = 'inline';
    }
    this.elements.chat.appendChild(msg);
    this.scrollToBottom();
    return msg;
  }

  addSystemMessage(content) {
    const msg = document.createElement('div');
    msg.className = 'message system';
    msg.innerHTML = `<div class="message-content">${content}</div>`;
    this.elements.chat.appendChild(msg);
    this.scrollToBottom();
  }

  renderSources(sources) {
    this.elements.sourcesList.innerHTML = '';

    sources.forEach(source => {
      const tpl = this.elements.tplSource.content.cloneNode(true);
      const item = tpl.querySelector('.source-item');

      // ✅ Mostra nome do documento + seção + página
      const docName = source.source?.split('/').pop() || 'Documento';
      item.querySelector('.source-section').textContent = source.section || 'Seção desconhecida';
      item.querySelector('.source-page').textContent = `${docName} • Pág. ${source.page || '?'}`;
      item.querySelector('.source-preview').textContent = source.preview;

      this.elements.sourcesList.appendChild(item);
    });
  }

  scrollToBottom() {
    this.elements.chat.scrollTop = this.elements.chat.scrollHeight;
  }
}

// Initialize on DOM ready
document.addEventListener('DOMContentLoaded', () => {
  window.chat = new RAGChat();
});

// Graceful degradation if WebSocket fails
if (!window.WebSocket) {
  document.addEventListener('DOMContentLoaded', () => {
    const input = document.getElementById('user-input');
    input.placeholder = '⚠️ WebSocket não suportado. Use um navegador moderno.';
    input.disabled = true;
  });
}