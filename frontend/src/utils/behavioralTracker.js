/**
 * Behavioral Tracker
 * 
 * This module collects user interaction data for fraud detection and analytics.
 * It tracks mouse movements, keystrokes, form interactions, and device information.
 */

class BehavioralTracker {
  constructor(options = {}) {
    // Configuration with defaults
    this.config = {
      endpoint: '/api/behavioral',
      batchSize: 20, // Number of events to batch before sending
      maxEvents: 1000, // Maximum number of events to store in memory
      sessionTimeout: 30 * 60 * 1000, // 30 minutes of inactivity before new session
      heartbeatInterval: 60 * 1000, // Send heartbeat every minute
      trackMouse: true,
      trackKeys: true,
      trackClicks: true,
      trackScroll: true,
      trackForms: true,
      trackErrors: true,
      trackTiming: true,
      trackDeviceInfo: true,
      trackNetwork: true,
      debug: false,
      ...options
    };

    // State
    this.events = [];
    this.sessionId = this._generateSessionId();
    this.deviceId = this._getDeviceId();
    this.lastActivity = Date.now();
    this.pageStartTime = performance.now();
    this.heartbeatTimer = null;
    this.isTracking = false;
    this.userId = null;
    this.meta = {};

    // Bind methods
    this._onMouseMove = this._throttle(this._onMouseMove.bind(this), 100);
    this._onKeyPress = this._onKeyPress.bind(this);
    this._onClick = this._onClick.bind(this);
    this._onScroll = this._throttle(this._onScroll.bind(this), 200);
    this._onBeforeUnload = this._onBeforeUnload.bind(this);
    this._onVisibilityChange = this._onVisibilityChange.bind(this);
    this._onError = this._onError.bind(this);
    this._onUnhandledRejection = this._onUnhandledRejection.bind(this);
    this._onInput = this._onInput.bind(this);
    this._onFocus = this._onFocus.bind(this);
    this._onBlur = this._onBlur.bind(this);
    this._onSubmit = this._onSubmit.bind(this);
    this._onCopy = this._onCopy.bind(this);
    this._onPaste = this._onPaste.bind(this);
    this._onCut = this._onCut.bind(this);
    this._onSelect = this._onSelect.bind(this);
    this._onDrag = this._onDrag.bind(this);
    this._onDrop = this._onDrop.bind(this);
    this._onContextMenu = this._onContextMenu.bind(this);
    this._onResize = this._throttle(this._onResize.bind(this), 200);
    this._onOrientationChange = this._onOrientationChange.bind(this);
  }

  // ===== Public Methods =====

  /**
   * Start tracking user interactions
   */
  start() {
    if (this.isTracking) return;
    
    this.isTracking = true;
    this._log('Behavioral tracking started');
    
    // Set up event listeners
    this._setupEventListeners();
    
    // Record page view
    this._recordPageView();
    
    // Start heartbeat
    this._startHeartbeat();
    
    // Record initial device info
    if (this.config.trackDeviceInfo) {
      this._recordDeviceInfo();
    }
    
    // Record initial network info
    if (this.config.trackNetwork) {
      this._recordNetworkInfo();
    }
    
    // Record performance metrics
    if (this.config.trackTiming && 'performance' in window) {
      this._recordPerformanceMetrics();
    }
    
    // Add unload handler to send any remaining events
    window.addEventListener('beforeunload', this._onBeforeUnload);
    
    // Track visibility changes
    document.addEventListener('visibilitychange', this._onVisibilityChange);
    
    // Track errors
    if (this.config.trackErrors) {
      window.addEventListener('error', this._onError);
      window.addEventListener('unhandledrejection', this._onUnhandledRejection);
    }
    
    // Send initial batch after a short delay
    setTimeout(() => this._checkAndSendBatch(), 1000);
  }

  /**
   * Stop tracking user interactions
   */
  stop() {
    if (!this.isTracking) return;
    
    this.isTracking = false;
    this._log('Behavioral tracking stopped');
    
    // Remove event listeners
    this._removeEventListeners();
    
    // Stop heartbeat
    this._stopHeartbeat();
    
    // Remove unload handler
    window.removeEventListener('beforeunload', this._onBeforeUnload);
    document.removeEventListener('visibilitychange', this._onVisibilityChange);
    
    if (this.config.trackErrors) {
      window.removeEventListener('error', this._onError);
      window.removeEventListener('unhandledrejection', this._onUnhandledRejection);
    }
    
    // Send any remaining events
    this._sendBatch();
  }

  /**
   * Set user ID for the current session
   * @param {string} userId - User identifier
   */
  setUserId(userId) {
    this.userId = userId;
    this._log(`User ID set to: ${userId}`);
    
    // Update the session with the user ID
    this._updateSession({ userId });
  }

  /**
   * Add custom metadata to events
   * @param {Object} meta - Key-value pairs of metadata
   */
  setMetadata(meta) {
    this.meta = { ...this.meta, ...meta };
    this._log('Metadata updated:', this.meta);
  }

  /**
   * Track a custom event
   * @param {string} eventType - Type of the event
   * @param {Object} data - Event data
   */
  trackEvent(eventType, data = {}) {
    if (!this.isTracking) return;
    
    const event = this._createEvent('custom', {
      eventType,
      ...data
    });
    
    this._addEvent(event);
    return event;
  }

  /**
   * Track a page view
   * @param {string} [page] - Page URL (defaults to current URL)
   * @param {string} [title] - Page title (defaults to document title)
   */
  trackPageView(page, title) {
    if (!this.isTracking) return;
    
    const event = this._createEvent('pageview', {
      url: page || window.location.href,
      title: title || document.title,
      referrer: document.referrer,
      width: window.innerWidth,
      height: window.innerHeight
    });
    
    this._addEvent(event);
    return event;
  }

  // ===== Event Handlers =====

  _onMouseMove(event) {
    if (!this.config.trackMouse) return;
    
    this._addEvent(
      this._createEvent('mousemove', {
        x: event.clientX,
        y: event.clientY,
        pageX: event.pageX,
        pageY: event.pageY,
        screenX: event.screenX,
        screenY: event.screenY,
        target: this._getElementInfo(event.target),
        buttons: event.buttons,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onKeyPress(event) {
    if (!this.config.trackKeys) return;
    
    // Skip system key combinations
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    
    this._addEvent(
      this._createEvent('keypress', {
        key: event.key,
        code: event.code,
        keyCode: event.keyCode,
        which: event.which,
        target: this._getElementInfo(event.target),
        isComposing: event.isComposing,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onClick(event) {
    if (!this.config.trackClicks) return;
    
    this._addEvent(
      this._createEvent('click', {
        x: event.clientX,
        y: event.clientY,
        button: event.button,
        buttons: event.buttons,
        target: this._getElementInfo(event.target),
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onScroll() {
    if (!this.config.trackScroll) return;
    
    this._addEvent(
      this._createEvent('scroll', {
        scrollX: window.scrollX,
        scrollY: window.scrollY,
        scrollHeight: document.documentElement.scrollHeight,
        scrollWidth: document.documentElement.scrollWidth,
        innerHeight: window.innerHeight,
        innerWidth: window.innerWidth,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onInput(event) {
    if (!this.config.trackForms) return;
    
    const target = event.target;
    const tagName = target.tagName.toLowerCase();
    
    // Only track form inputs, textareas, and contenteditable elements
    if (!['input', 'textarea', 'select'].includes(tagName) && 
        !target.isContentEditable) {
      return;
    }
    
    let value = '';
    let valueLength = 0;
    
    if (target.isContentEditable) {
      value = target.innerText || '';
      valueLength = value.length;
    } else {
      const type = target.type ? target.type.toLowerCase() : 'text';
      
      // Don't record sensitive data
      if (['password', 'credit-card', 'cc-number', 'cvv', 'ssn', 'password'].includes(type)) {
        value = '[REDACTED]';
        valueLength = target.value ? target.value.length : 0;
      } else {
        value = target.value || '';
        valueLength = value.length;
      }
    }
    
    this._addEvent(
      this._createEvent('input', {
        target: this._getElementInfo(target),
        value: value,
        valueLength: valueLength,
        inputType: event.inputType || 'unknown',
        isComposing: event.isComposing,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onFocus(event) {
    if (!this.config.trackForms) return;
    
    this._addEvent(
      this._createEvent('focus', {
        target: this._getElementInfo(event.target),
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onBlur(event) {
    if (!this.config.trackForms) return;
    
    this._addEvent(
      this._createEvent('blur', {
        target: this._getElementInfo(event.target),
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onSubmit(event) {
    if (!this.config.trackForms) return;
    
    // Prevent default to avoid page reload if it's a form submission
    if (event.preventDefault) {
      event.preventDefault();
    }
    
    const form = event.target;
    const formData = {};
    
    // Collect form data (excluding sensitive fields)
    if (form.elements) {
      Array.from(form.elements).forEach(element => {
        if (element.name && element.type !== 'password' && element.type !== 'hidden') {
          formData[element.name] = element.value || '';
        }
      });
    }
    
    this._addEvent(
      this._createEvent('form_submit', {
        target: this._getElementInfo(form),
        formData: formData,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
    
    // Submit the form programmatically if needed
    if (this.config.autoSubmitForms) {
      form.submit();
    }
    
    return false;
  }

  _onCopy(event) {
    if (!this.config.trackForms) return;
    
    this._addEvent(
      this._createEvent('copy', {
        target: this._getElementInfo(event.target),
        clipboardData: event.clipboardData ? {
          types: event.clipboardData.types,
          text: event.clipboardData.getData('text/plain')
        } : null,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onPaste(event) {
    if (!this.config.trackForms) return;
    
    this._addEvent(
      this._createEvent('paste', {
        target: this._getElementInfo(event.target),
        clipboardData: event.clipboardData ? {
          types: event.clipboardData.types,
          text: event.clipboardData.getData('text/plain')
        } : null,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onCut(event) {
    if (!this.config.trackForms) return;
    
    this._addEvent(
      this._createEvent('cut', {
        target: this._getElementInfo(event.target),
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onSelect(event) {
    if (!this.config.trackForms) return;
    
    const target = event.target;
    const selection = window.getSelection ? window.getSelection().toString() : '';
    
    this._addEvent(
      this._createEvent('select', {
        target: this._getElementInfo(target),
        selection: selection,
        selectionLength: selection.length,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onDrag(event) {
    if (!this.config.trackMouse) return;
    
    this._addEvent(
      this._createEvent('drag', {
        target: this._getElementInfo(event.target),
        clientX: event.clientX,
        clientY: event.clientY,
        pageX: event.pageX,
        pageY: event.pageY,
        screenX: event.screenX,
        screenY: event.screenY,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onDrop(event) {
    if (!this.config.trackMouse) return;
    
    this._addEvent(
      this._createEvent('drop', {
        target: this._getElementInfo(event.target),
        clientX: event.clientX,
        clientY: event.clientY,
        dataTransfer: event.dataTransfer ? {
          types: event.dataTransfer.types,
          files: event.dataTransfer.files ? event.dataTransfer.files.length : 0,
          items: event.dataTransfer.items ? event.dataTransfer.items.length : 0
        } : null,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onContextMenu(event) {
    if (!this.config.trackClicks) return;
    
    this._addEvent(
      this._createEvent('contextmenu', {
        target: this._getElementInfo(event.target),
        clientX: event.clientX,
        clientY: event.clientY,
        pageX: event.pageX,
        pageY: event.pageY,
        screenX: event.screenX,
        screenY: event.screenY,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onResize() {
    this._addEvent(
      this._createEvent('resize', {
        width: window.innerWidth,
        height: window.innerHeight,
        outerWidth: window.outerWidth,
        outerHeight: window.outerHeight,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onOrientationChange() {
    this._addEvent(
      this._createEvent('orientationchange', {
        orientation: window.orientation,
        angle: window.screen && window.screen.orientation ? 
               window.screen.orientation.angle : null,
        type: window.screen && window.screen.orientation ? 
              window.screen.orientation.type : null,
        timeInDocument: performance.now() - this.pageStartTime
      })
    );
  }

  _onError(event) {
    if (!this.config.trackErrors) return;
    
    // Skip ResizeObserver loop errors which are usually harmless
    if (event.message && event.message.includes('ResizeObserver')) return;
    
    let errorInfo = {
      message: event.message,
      filename: event.filename,
      lineno: event.lineno,
      colno: event.colno,
      error: null
    };
    
    if (event.error) {
      errorInfo.error = {
        name: event.error.name,
        message: event.error.message,
        stack: event.error.stack
      };
    }
    
    this._addEvent(
      this._createEvent('error', errorInfo)
    );
    
    // Allow the error to propagate
    return false;
  }

  _onUnhandledRejection(event) {
    if (!this.config.trackErrors) return;
    
    let reason = event.reason;
    let errorInfo = {
      type: 'unhandledrejection',
      reason: {
        message: reason instanceof Error ? reason.message : String(reason),
        stack: reason instanceof Error ? reason.stack : undefined,
        name: reason instanceof Error ? reason.name : undefined
      }
    };
    
    this._addEvent(
      this._createEvent('error', errorInfo)
    );
  }

  _onBeforeUnload() {
    // Send any remaining events before the page unloads
    this._sendBatch(true);
  }

  _onVisibilityChange() {
    if (document.visibilityState === 'hidden') {
      // Page is being hidden, send any pending events
      this._sendBatch(true);
    } else {
      // Page is visible again, record a visibility change event
      this._addEvent(
        this._createEvent('visibilitychange', {
          visibilityState: document.visibilityState,
          timeInDocument: performance.now() - this.pageStartTime
        })
      );
    }
  }

  // ===== Private Methods =====

  _setupEventListeners() {
    // Mouse events
    if (this.config.trackMouse) {
      document.addEventListener('mousemove', this._onMouseMove);
      document.addEventListener('mousedown', this._onClick);
      document.addEventListener('mouseup', this._onClick);
      document.addEventListener('dragover', this._onDrag);
      document.addEventListener('drag', this._onDrag);
      document.addEventListener('drop', this._onDrop);
      document.addEventListener('contextmenu', this._onContextMenu);
      window.addEventListener('resize', this._onResize);
    }
    
    // Keyboard events
    if (this.config.trackKeys) {
      document.addEventListener('keydown', this._onKeyPress);
      document.addEventListener('keyup', this._onKeyPress);
      document.addEventListener('keypress', this._onKeyPress);
    }
    
    // Click events
    if (this.config.trackClicks) {
      document.addEventListener('click', this._onClick);
      document.addEventListener('dblclick', this._onClick);
    }
    
    // Scroll events
    if (this.config.trackScroll) {
      window.addEventListener('scroll', this._onScroll);
    }
    
    // Form events
    if (this.config.trackForms) {
      document.addEventListener('input', this._onInput);
      document.addEventListener('focus', this._onFocus, true);
      document.addEventListener('blur', this._onBlur, true);
      document.addEventListener('submit', this._onSubmit, true);
      document.addEventListener('copy', this._onCopy);
      document.addEventListener('paste', this._onPaste);
      document.addEventListener('cut', this._onCut);
      document.addEventListener('select', this._onSelect);
    }
    
    // Orientation change
    window.addEventListener('orientationchange', this._onOrientationChange);
    
    // Page visibility
    document.addEventListener('visibilitychange', this._onVisibilityChange);
  }

  _removeEventListeners() {
    // Remove all event listeners
    document.removeEventListener('mousemove', this._onMouseMove);
    document.removeEventListener('mousedown', this._onClick);
    document.removeEventListener('mouseup', this._onClick);
    document.removeEventListener('dragover', this._onDrag);
    document.removeEventListener('drag', this._onDrag);
    document.removeEventListener('drop', this._onDrop);
    document.removeEventListener('contextmenu', this._onContextMenu);
    window.removeEventListener('resize', this._onResize);
    
    document.removeEventListener('keydown', this._onKeyPress);
    document.removeEventListener('keyup', this._onKeyPress);
    document.removeEventListener('keypress', this._onKeyPress);
    
    document.removeEventListener('click', this._onClick);
    document.removeEventListener('dblclick', this._onClick);
    
    window.removeEventListener('scroll', this._onScroll);
    
    document.removeEventListener('input', this._onInput);
    document.removeEventListener('focus', this._onFocus, true);
    document.removeEventListener('blur', this._onBlur, true);
    document.removeEventListener('submit', this._onSubmit, true);
    document.removeEventListener('copy', this._onCopy);
    document.removeEventListener('paste', this._onPaste);
    document.removeEventListener('cut', this._onCut);
    document.removeEventListener('select', this._onSelect);
    
    window.removeEventListener('orientationchange', this._onOrientationChange);
    document.removeEventListener('visibilitychange', this._onVisibilityChange);
  }

  _createEvent(type, data = {}) {
    const timestamp = new Date().toISOString();
    const eventId = this._generateEventId();
    
    return {
      eventId,
      type,
      timestamp,
      sessionId: this.sessionId,
      deviceId: this.deviceId,
      userId: this.userId,
      url: window.location.href,
      referrer: document.referrer,
      pageTitle: document.title,
      userAgent: navigator.userAgent,
      language: navigator.language || navigator.userLanguage || '',
      timezone: Intl ? Intl.DateTimeFormat().resolvedOptions().timeZone : '',
      screen: {
        width: window.screen.width,
        height: window.screen.height,
        availWidth: window.screen.availWidth,
        availHeight: window.screen.availHeight,
        colorDepth: window.screen.colorDepth,
        pixelDepth: window.screen.pixelDepth,
        orientation: window.screen.orientation ? window.screen.orientation.type : ''
      },
      viewport: {
        width: window.innerWidth,
        height: window.innerHeight,
        pixelRatio: window.devicePixelRatio || 1
      },
      timezoneOffset: new Date().getTimezoneOffset(),
      timeInDocument: performance.now() - this.pageStartTime,
      ...data,
      meta: {
        ...this.meta,
        ...(data.meta || {})
      }
    };
  }

  _addEvent(event) {
    if (!this.isTracking) return;
    
    // Update last activity timestamp
    this.lastActivity = Date.now();
    
    // Add to event queue
    this.events.push(event);
    
    // Check if we should send a batch
    if (this.events.length >= this.config.batchSize) {
      this._sendBatch();
    }
    
    // Limit the number of events in memory
    if (this.events.length > this.config.maxEvents) {
      this.events = this.events.slice(-this.config.maxEvents);
    }
    
    return event;
  }

  _checkAndSendBatch() {
    if (this.events.length > 0) {
      this._sendBatch();
    }
  }

  async _sendBatch(isPageExit = false) {
    if (this.events.length === 0) return;
    
    // Take a copy of the current events and clear the queue
    const eventsToSend = [...this.events];
    this.events = [];
    
    // If this is a page exit, use sendBeacon if available
    if (isPageExit && navigator.sendBeacon) {
      try {
        const blob = new Blob(
          [JSON.stringify({ events: eventsToSend })], 
          { type: 'application/json' }
        );
        
        const success = navigator.sendBeacon(this.config.endpoint, blob);
        
        if (!success) {
          this._log('Failed to send events with sendBeacon');
          // Fall back to fetch if sendBeacon fails
          await this._sendWithFetch(eventsToSend);
        } else {
          this._log(`Sent ${eventsToSend.length} events via sendBeacon`);
        }
      } catch (error) {
        this._log('Error sending events with sendBeacon:', error);
        // Fall back to fetch if sendBeacon throws
        await this._sendWithFetch(eventsToSend);
      }
    } else {
      // Use fetch for normal batching
      await this._sendWithFetch(eventsToSend);
    }
  }

  async _sendWithFetch(events) {
    try {
      const response = await fetch(this.config.endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Requested-With': 'XMLHttpRequest'
        },
        body: JSON.stringify({ events }),
        keepalive: true // Keep the request alive even if the page is unloaded
      });
      
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      
      this._log(`Successfully sent ${events.length} events`);
      return true;
    } catch (error) {
      this._log('Error sending events:', error);
      
      // Requeue the events if there was an error
      this.events = [...events, ...this.events];
      
      // Truncate if we've hit the max events
      if (this.events.length > this.config.maxEvents) {
        this.events = this.events.slice(0, this.config.maxEvents);
      }
      
      return false;
    }
  }

  _startHeartbeat() {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
    }
    
    this.heartbeatTimer = setInterval(() => {
      this._sendHeartbeat();
    }, this.config.heartbeatInterval);
    
    // Send initial heartbeat
    this._sendHeartbeat();
  }

  _stopHeartbeat() {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  _sendHeartbeat() {
    if (!this.isTracking) return;
    
    const now = Date.now();
    const sessionDuration = (now - this.pageStartTime) / 1000; // in seconds
    
    this._addEvent(
      this._createEvent('heartbeat', {
        sessionDuration,
        eventsInSession: this.events.length,
        memory: this._getMemoryInfo(),
        connection: this._getConnectionInfo(),
        battery: this._getBatteryInfo()
      })
    );
    
    // Force send the heartbeat
    this._sendBatch();
  }

  _recordPageView() {
    const timing = {};
    
    // Get navigation timing if available
    if (window.performance && performance.timing) {
      const pt = performance.timing;
      const navigationStart = pt.navigationStart;
      
      timing = {
        navigationStart: new Date(navigationStart).toISOString(),
        domLoading: pt.domLoading - navigationStart,
        domInteractive: pt.domInteractive - navigationStart,
        domContentLoaded: pt.domContentLoadedEventStart - navigationStart,
        domComplete: pt.domComplete - navigationStart,
        loadEventStart: pt.loadEventStart - navigationStart,
        loadEventEnd: pt.loadEventEnd - navigationStart,
        firstPaint: 0,
        firstContentfulPaint: 0,
        firstInputDelay: 0,
        largestContentfulPaint: 0,
        cumulativeLayoutShift: 0
      };
      
      // Get paint timing if available
      if (window.performance.getEntriesByType) {
        const paintEntries = performance.getEntriesByType('paint');
        paintEntries.forEach(entry => {
          if (entry.name === 'first-paint') {
            timing.firstPaint = Math.round(entry.startTime);
          } else if (entry.name === 'first-contentful-paint') {
            timing.firstContentfulPaint = Math.round(entry.startTime);
          }
        });
        
        // Get Largest Contentful Paint (LCP)
        const lcpEntries = performance.getEntriesByType('largest-contentful-paint');
        if (lcpEntries.length > 0) {
          timing.largestContentfulPaint = Math.round(lcpEntries[lcpEntries.length - 1].startTime);
        }
        
        // Get Cumulative Layout Shift (CLS)
        const clsEntries = performance.getEntriesByType('layout-shift');
        if (clsEntries.length > 0) {
          timing.cumulativeLayoutShift = clsEntries.reduce(
            (sum, entry) => sum + entry.value, 0
          );
        }
      }
      
      // Get First Input Delay (FID) from PerformanceObserver if available
      if (window.PerformanceObserver) {
        const observer = new PerformanceObserver((list) => {
          const entries = list.getEntries();
          for (const entry of entries) {
            if (entry.entryType === 'first-input') {
              timing.firstInputDelay = Math.round(entry.processingStart - entry.startTime);
              observer.disconnect();
              break;
            }
          }
        });
        
        observer.observe({
          type: 'first-input',
          buffered: true
        });
      }
    }
    
    this._addEvent(
      this._createEvent('pageview', {
        url: window.location.href,
        referrer: document.referrer,
        title: document.title,
        timing,
        visibility: document.visibilityState,
        timeToInteractive: this._getTimeToInteractive(),
        domSize: document.getElementsByTagName('*').length,
        domDepth: this._getDomDepth(),
        resourceTiming: this._getResourceTiming()
      })
    );
  }

  _recordDeviceInfo() {
    const deviceInfo = {
      userAgent: navigator.userAgent,
      platform: navigator.platform,
      vendor: navigator.vendor,
      language: navigator.language,
      languages: Array.isArray(navigator.languages) ? navigator.languages : [navigator.language],
      cookieEnabled: navigator.cookieEnabled,
      doNotTrack: navigator.doNotTrack === '1' || window.doNotTrack === '1',
      hardwareConcurrency: navigator.hardwareConcurrency || 0,
      deviceMemory: navigator.deviceMemory || 0,
      maxTouchPoints: navigator.maxTouchPoints || 0,
      pdfViewerEnabled: navigator.pdfViewerEnabled,
      webdriver: navigator.webdriver || false,
      webkitPersistentStorage: !!navigator.webkitPersistentStorage,
      webkitTemporaryStorage: !!navigator.webkitTemporaryStorage,
      devicePixelRatio: window.devicePixelRatio || 1,
      colorGamut: this._getColorGamut(),
      hdr: this._getHdrSupport(),
      cpuCores: navigator.hardwareConcurrency || 0,
      deviceMemory: navigator.deviceMemory || 0,
      connection: this._getConnectionInfo(),
      battery: this._getBatteryInfo(),
      timezone: Intl ? Intl.DateTimeFormat().resolvedOptions().timeZone : '',
      timezoneOffset: new Date().getTimezoneOffset(),
      screen: {
        width: window.screen.width,
        height: window.screen.height,
        availWidth: window.screen.availWidth,
        availHeight: window.screen.availHeight,
        colorDepth: window.screen.colorDepth,
        pixelDepth: window.screen.pixelDepth,
        orientation: window.screen.orientation ? window.screen.orientation.type : ''
      },
      viewport: {
        width: window.innerWidth,
        height: window.innerHeight,
        pixelRatio: window.devicePixelRatio || 1
      },
      plugins: this._getPlugins(),
      mimeTypes: this._getMimeTypes(),
      fonts: this._detectFonts(),
      webgl: this._getWebGLInfo(),
      canvas: this._getCanvasFingerprint(),
      audioContext: this._getAudioFingerprint(),
      touchSupport: this._getTouchSupport(),
      mediaDevices: this._getMediaDevices(),
      storage: this._getStorageInfo(),
      permissions: this._getPermissions(),
      features: this._detectFeatures(),
      performance: this._getPerformanceInfo()
    };
    
    this._addEvent(
      this._createEvent('device_info', deviceInfo)
    );
  }

  _recordNetworkInfo() {
    const connection = this._getConnectionInfo();
    
    this._addEvent(
      this._createEvent('network_info', {
        connection,
        online: navigator.onLine,
        downlink: connection.downlink,
        downlinkMax: connection.downlinkMax,
        effectiveType: connection.effectiveType,
        rtt: connection.rtt,
        saveData: connection.saveData,
        type: connection.type
      })
    );
  }

  _recordPerformanceMetrics() {
    if (!window.performance || !window.performance.getEntriesByType) return;
    
    const metrics = {
      navigation: {},
      paint: {},
      resource: [],
      longTasks: [],
      layoutShifts: [],
      firstInputDelay: null,
      cumulativeLayoutShift: 0
    };
    
    // Navigation Timing
    const navigationEntries = performance.getEntriesByType('navigation');
    if (navigationEntries.length > 0) {
      const navEntry = navigationEntries[0];
      metrics.navigation = {
        type: navEntry.type,
        redirectCount: navEntry.redirectCount,
        domComplete: navEntry.domComplete,
        domContentLoaded: navEntry.domContentLoadedEventEnd,
        domInteractive: navEntry.domInteractive,
        loadEventStart: navEntry.loadEventStart,
        loadEventEnd: navEntry.loadEventEnd,
        redirectTime: navEntry.redirectEnd - navEntry.redirectStart,
        fetchStart: navEntry.fetchStart,
        domainLookupStart: navEntry.domainLookupStart,
        domainLookupEnd: navEntry.domainLookupEnd,
        connectStart: navEntry.connectStart,
        connectEnd: navEntry.connectEnd,
        secureConnectionStart: navEntry.secureConnectionStart,
        requestStart: navEntry.requestStart,
        responseStart: navEntry.responseStart,
        responseEnd: navEntry.responseEnd,
        transferSize: navEntry.transferSize,
        encodedBodySize: navEntry.encodedBodySize,
        decodedBodySize: navEntry.decodedBodySize,
        serverTiming: navEntry.serverTiming || []
      };
    }
    
    // Paint Timing
    const paintEntries = performance.getEntriesByType('paint');
    paintEntries.forEach(entry => {
      metrics.paint[entry.name] = Math.round(entry.startTime);
    });
    
    // Resource Timing
    const resourceEntries = performance.getEntriesByType('resource');
    metrics.resource = resourceEntries.map(entry => ({
      name: entry.name,
      entryType: entry.entryType,
      startTime: Math.round(entry.startTime),
      duration: Math.round(entry.duration),
      initiatorType: entry.initiatorType,
      nextHopProtocol: entry.nextHopProtocol,
      workerStart: entry.workerStart,
      redirectStart: entry.redirectStart,
      redirectEnd: entry.redirectEnd,
      fetchStart: entry.fetchStart,
      domainLookupStart: entry.domainLookupStart,
      domainLookupEnd: entry.domainLookupEnd,
      connectStart: entry.connectStart,
      connectEnd: entry.connectEnd,
      secureConnectionStart: entry.secureConnectionStart,
      requestStart: entry.requestStart,
      responseStart: entry.responseStart,
      responseEnd: entry.responseEnd,
      transferSize: entry.transferSize,
      encodedBodySize: entry.encodedBodySize,
      decodedBodySize: entry.decodedBodySize,
      serverTiming: entry.serverTiming || []
    }));
    
    // Long Tasks
    if (window.PerformanceObserver) {
      const observer = new PerformanceObserver((list) => {
        const entries = list.getEntries();
        for (const entry of entries) {
          if (entry.entryType === 'longtask') {
            metrics.longTasks.push({
              startTime: Math.round(entry.startTime),
              duration: Math.round(entry.duration),
              name: entry.name,
              attribution: entry.attribution
            });
          } else if (entry.entryType === 'layout-shift') {
            metrics.layoutShifts.push({
              startTime: Math.round(entry.startTime),
              value: entry.value,
              hadRecentInput: entry.hadRecentInput,
              lastInputTime: entry.lastInputTime,
              sources: entry.sources
            });
            metrics.cumulativeLayoutShift += entry.value;
          } else if (entry.entryType === 'first-input') {
            metrics.firstInputDelay = Math.round(entry.processingStart - entry.startTime);
          }
        }
      });
      
      observer.observe({
        entryTypes: ['longtask', 'layout-shift', 'first-input']
      });
    }
    
    // Record the metrics
    this._addEvent(
      this._createEvent('performance_metrics', metrics)
    );
  }

  _updateSession(data) {
    // In a real implementation, this would update the session on the server
    this._log('Updating session:', data);
  }

  // ===== Helper Methods =====

  _generateSessionId() {
    // Generate a unique session ID
    return 'sess_' + Math.random().toString(36).substr(2, 9);
  }

  _generateEventId() {
    // Generate a unique event ID
    return 'evt_' + Math.random().toString(36).substr(2, 9);
  }

  _getDeviceId() {
    // Try to get a persistent device ID from localStorage
    let deviceId = localStorage.getItem('deviceId');
    
    // If not found, generate a new one and store it
    if (!deviceId) {
      deviceId = 'dev_' + Math.random().toString(36).substr(2, 9);
      
      try {
        localStorage.setItem('deviceId', deviceId);
      } catch (e) {
        // If localStorage is not available, use a temporary ID
        this._log('localStorage not available, using temporary device ID');
      }
    }
    
    return deviceId;
  }

  _getElementInfo(element) {
    if (!element || !element.tagName) return null;
    
    const tagName = element.tagName.toLowerCase();
    const id = element.id ? `#${element.id}` : '';
    const classes = element.className && typeof element.className === 'string' ? 
      `.${element.className.split(/\s+/).join('.')}` : '';
    
    // Get the element's position in the DOM
    let path = [];
    let current = element;
    let depth = 0;
    
    while (current && depth < 10) { // Limit depth to prevent infinite loops
      const tag = current.tagName ? current.tagName.toLowerCase() : '';
      const id = current.id ? `#${current.id}` : '';
      const className = current.className && typeof current.className === 'string' ? 
        `.${current.className.split(/\s+/).join('.')}` : '';
      
      path.unshift(tag + id + className);
      
      if (current === document.documentElement || !current.parentNode) {
        break;
      }
      
      current = current.parentNode;
      depth++;
    }
    
    // Get element's position in its parent
    let siblingIndex = 0;
    if (element.parentNode) {
      const siblings = Array.from(element.parentNode.children);
      siblingIndex = siblings.indexOf(element);
    }
    
    // Get element's text content (truncated)
    let textContent = '';
    try {
      textContent = element.textContent ? 
        element.textContent.trim().substring(0, 100) : '';
    } catch (e) {
      // Ignore errors accessing textContent
    }
    
    // Get element's attributes (excluding sensitive ones)
    const attributes = {};
    if (element.attributes) {
      for (let i = 0; i < element.attributes.length; i++) {
        const attr = element.attributes[i];
        const name = attr.name.toLowerCase();
        
        // Skip sensitive or large attributes
        if (['src', 'href', 'style', 'class', 'id'].includes(name) || 
            name.startsWith('data-') || 
            name.startsWith('aria-') ||
            name.includes('password') ||
            name.includes('token') ||
            name.includes('secret') ||
            name.includes('key')) {
          continue;
        }
        
        attributes[name] = attr.value;
      }
    }
    
    // Get computed styles (limited set)
    const computedStyle = {};
    if (window.getComputedStyle) {
      try {
        const style = window.getComputedStyle(element);
        const styleProps = [
          'display', 'position', 'visibility', 'opacity', 'zIndex',
          'width', 'height', 'top', 'right', 'bottom', 'left',
          'margin', 'padding', 'border', 'background', 'color',
          'fontSize', 'fontWeight', 'textAlign', 'verticalAlign'
        ];
        
        styleProps.forEach(prop => {
          computedStyle[prop] = style.getPropertyValue(prop);
        });
      } catch (e) {
        // Ignore errors accessing computed styles
      }
    }
    
    // Get element's position and dimensions
    let rect = {};
    try {
      const domRect = element.getBoundingClientRect();
      rect = {
        x: Math.round(domRect.x),
        y: Math.round(domRect.y),
        width: Math.round(domRect.width),
        height: Math.round(domRect.height),
        top: Math.round(domRect.top),
        right: Math.round(domRect.right),
        bottom: Math.round(domRect.bottom),
        left: Math.round(domRect.left)
      };
    } catch (e) {
      // Ignore errors getting bounding rect
    }
    
    // Check if element is visible
    let isVisible = false;
    try {
      const style = window.getComputedStyle(element);
      isVisible = !!(element.offsetWidth || element.offsetHeight || element.getClientRects().length) &&
                  style.visibility !== 'hidden' && 
                  style.display !== 'none' &&
                  style.opacity !== '0';
    } catch (e) {
      // Ignore errors checking visibility
    }
    
    return {
      tagName: tagName,
      id: element.id || '',
      className: element.className || '',
      name: element.name || '',
      type: element.type || '',
      value: element.value || '',
      textContent: textContent,
      selector: `${tagName}${id}${classes}`,
      xpath: this._getXPath(element),
      path: path.join(' > '),
      siblingIndex: siblingIndex,
      attributes: attributes,
      computedStyle: computedStyle,
      rect: rect,
      isVisible: isVisible,
      isConnected: element.isConnected,
      isContentEditable: element.isContentEditable,
      nodeType: element.nodeType,
      nodeName: element.nodeName,
      hasChildNodes: element.hasChildNodes(),
      childElementCount: element.childElementCount || 0
    };
  }

  _getXPath(element) {
    if (!element || !element.ownerDocument) return '';
    
    if (element.id) {
      return `//*[@id="${element.id}"]`;
    }
    
    if (element === document.body) {
      return '/html/body';
    }
    
    let ix = 0;
    const siblings = element.parentNode ? element.parentNode.children : [];
    
    for (let i = 0; i < siblings.length; i++) {
      const sibling = siblings[i];
      
      if (sibling === element) {
        return this._getXPath(element.parentNode) + 
               '/' + 
               element.tagName.toLowerCase() + 
               (ix > 0 ? '[' + (ix + 1) + ']' : '');
      }
      
      if (sibling.nodeType === 1 && sibling.tagName === element.tagName) {
        ix++;
      }
    }
    
    return '';
  }

  _getTimeToInteractive() {
    // This is a simplified version - in a real implementation, you'd use the TTI polyfill
    // or calculate it based on network idle times and long tasks
    if (!window.performance || !window.performance.timing) return 0;
    
    const timing = window.performance.timing;
    const navigationStart = timing.navigationStart;
    
    // Use DOMContentLoaded as a fallback for TTI
    return timing.domContentLoadedEventEnd - navigationStart;
  }

  _getDomDepth() {
    let maxDepth = 0;
    
    function getDepth(node, depth) {
      if (node.children) {
        for (let i = 0; i < node.children.length; i++) {
          maxDepth = Math.max(maxDepth, depth);
          getDepth(node.children[i], depth + 1);
        }
      }
      return maxDepth;
    }
    
    return getDepth(document.documentElement, 0);
  }

  _getResourceTiming() {
    if (!window.performance || !window.performance.getEntriesByType) return [];
    
    const resources = performance.getEntriesByType('resource');
    return resources.map(resource => ({
      name: resource.name,
      entryType: resource.entryType,
      startTime: Math.round(resource.startTime),
      duration: Math.round(resource.duration),
      initiatorType: resource.initiatorType,
      nextHopProtocol: resource.nextHopProtocol,
      workerStart: resource.workerStart,
      redirectStart: resource.redirectStart,
      redirectEnd: resource.redirectEnd,
      fetchStart: resource.fetchStart,
      domainLookupStart: resource.domainLookupStart,
      domainLookupEnd: resource.domainLookupEnd,
      connectStart: resource.connectStart,
      connectEnd: resource.connectEnd,
      secureConnectionStart: resource.secureConnectionStart,
      requestStart: resource.requestStart,
      responseStart: resource.responseStart,
      responseEnd: resource.responseEnd,
      transferSize: resource.transferSize,
      encodedBodySize: resource.encodedBodySize,
      decodedBodySize: resource.decodedBodySize,
      serverTiming: resource.serverTiming || []
    }));
  }

  _getMemoryInfo() {
    if (window.performance && window.performance.memory) {
      return {
        jsHeapSizeLimit: window.performance.memory.jsHeapSizeLimit,
        totalJSHeapSize: window.performance.memory.totalJSHeapSize,
        usedJSHeapSize: window.performance.memory.usedJSHeapSize,
        jsHeapSizeLimitMB: Math.round(window.performance.memory.jsHeapSizeLimit / 1048576),
        totalJSHeapSizeMB: Math.round(window.performance.memory.totalJSHeapSize / 1048576 * 100) / 100,
        usedJSHeapSizeMB: Math.round(window.performance.memory.usedJSHeapSize / 1048576 * 100) / 100
      };
    }
    return {};
  }

  _getConnectionInfo() {
    const connection = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
    
    if (connection) {
      return {
        downlink: connection.downlink,
        downlinkMax: connection.downlinkMax,
        effectiveType: connection.effectiveType,
        rtt: connection.rtt,
        saveData: connection.saveData,
        type: connection.type,
        onchange: connection.onchange !== undefined
      };
    }
    
    return {
      downlink: 0,
      downlinkMax: 0,
      effectiveType: 'unknown',
      rtt: 0,
      saveData: false,
      type: 'unknown',
      onchange: false
    };
  }

  _getBatteryInfo() {
    if (navigator.getBattery) {
      return navigator.getBattery().then(battery => ({
        charging: battery.charging,
        chargingTime: battery.chargingTime,
        dischargingTime: battery.dischargingTime,
        level: battery.level
      }));
    } else if (navigator.battery) {
      const battery = navigator.battery;
      return Promise.resolve({
        charging: battery.charging,
        chargingTime: battery.chargingTime,
        dischargingTime: battery.dischargingTime,
        level: battery.level
      });
    }
    
    return Promise.resolve({
      charging: null,
      chargingTime: null,
      dischargingTime: null,
      level: null
    });
  }

  _getColorGamut() {
    if (!window.matchMedia) return 'unknown';
    
    if (window.matchMedia('(color-gamut: p3)').matches) return 'p3';
    if (window.matchMedia('(color-gamut: rec2020)').matches) return 'rec2020';
    if (window.matchMedia('(color-gamut: srgb)').matches) return 'srgb';
    
    return 'unknown';
  }

  _getHdrSupport() {
    if (!window.matchMedia) return false;
    
    return (
      window.matchMedia('(dynamic-range: high)').matches ||
      window.matchMedia('(color-gamut: p3)').matches ||
      window.matchMedia('(color-gamut: rec2020)').matches
    );
  }

  _getPlugins() {
    const plugins = [];
    
    if (navigator.plugins) {
      for (let i = 0; i < navigator.plugins.length; i++) {
        const plugin = navigator.plugins[i];
        const pluginInfo = {
          name: plugin.name,
          description: plugin.description,
          filename: plugin.filename,
          length: plugin.length
        };
        
        // Get MIME types for this plugin
        const mimeTypes = [];
        for (let j = 0; j < plugin.length; j++) {
          const mimeType = plugin[j];
          mimeTypes.push({
            type: mimeType.type,
            description: mimeType.description,
            suffixes: mimeType.suffixes || ''
          });
        }
        
        pluginInfo.mimeTypes = mimeTypes;
        plugins.push(pluginInfo);
      }
    }
    
    return plugins;
  }

  _getMimeTypes() {
    const mimeTypes = [];
    
    if (navigator.mimeTypes) {
      for (let i = 0; i < navigator.mimeTypes.length; i++) {
        const mimeType = navigator.mimeTypes[i];
        mimeTypes.push({
          type: mimeType.type,
          description: mimeType.description || '',
          suffixes: mimeType.suffixes || '',
          enabledPlugin: mimeType.enabledPlugin ? {
            name: mimeType.enabledPlugin.name,
            description: mimeType.enabledPlugin.description || ''
          } : null
        });
      }
    }
    
    return mimeTypes;
  }

  _detectFonts() {
    // This is a simplified version - in a real implementation, you'd use a more
    // comprehensive font detection library like FontFaceSet.check() or FontDetect
    const fonts = [
      // System fonts
      'Arial', 'Arial Black', 'Arial Narrow', 'Arial Rounded MT Bold', 'Arial Unicode MS',
      'Calibri', 'Cambria', 'Candara', 'Century Gothic', 'Comic Sans MS', 'Consolas',
      'Constantia', 'Corbel', 'Courier New', 'DejaVu Sans', 'DejaVu Serif', 'Franklin Gothic Medium',
      'Garamond', 'Georgia', 'Helvetica', 'Impact', 'Lucida Console', 'Lucida Grande',
      'Lucida Sans Unicode', 'MS Gothic', 'MS PGothic', 'MS Sans Serif', 'MS Serif', 'Palatino Linotype',
      'Segoe UI', 'Tahoma', 'Times New Roman', 'Trebuchet MS', 'Verdana', 'Webdings', 'Wingdings',
      // Web fonts
      'Open Sans', 'Roboto', 'Lato', 'Oswald', 'Source Sans Pro', 'Montserrat', 'Raleway',
      'PT Sans', 'Ubuntu', 'Merriweather', 'Playfair Display', 'Lora', 'Nunito', 'Noto Sans',
      'Poppins', 'Roboto Condensed', 'Roboto Slab', 'Open Sans Condensed', 'Droid Sans', 'Droid Serif'
    ];
    
    const availableFonts = [];
    
    // Create a test element
    const testElement = document.createElement('span');
    testElement.style.position = 'absolute';
    testElement.style.visibility = 'hidden';
    testElement.style.fontSize = '72px';
    testElement.style.fontFamily = 'sans-serif';
    testElement.style.padding = '0';
    testElement.style.margin = '0';
    testElement.style.lineHeight = '1';
    testElement.innerHTML = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
    
    // Add to document
    document.body.appendChild(testElement);
    
    // Get default dimensions
    const defaultWidth = testElement.offsetWidth;
    const defaultHeight = testElement.offsetHeight;
    
    // Test each font
    for (const font of fonts) {
      testElement.style.fontFamily = `'${font}', sans-serif`;
      
      if (testElement.offsetWidth !== defaultWidth || testElement.offsetHeight !== defaultHeight) {
        availableFonts.push(font);
      }
    }
    
    // Clean up
    document.body.removeChild(testElement);
    
    return availableFonts;
  }

  _getWebGLInfo() {
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
      
      if (!gl) {
        return { supported: false };
      }
      
      const debugInfo = gl.getExtension('WEBGL_debug_renderer_info');
      
      return {
        supported: true,
        vendor: debugInfo ? gl.getParameter(debugInfo.UNMASKED_VENDOR_WEBGL) : null,
        renderer: debugInfo ? gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) : null,
        version: gl.getParameter(gl.VERSION),
        shadingLanguageVersion: gl.getParameter(gl.SHADING_LANGUAGE_VERSION),
        vendorMasked: gl.getParameter(gl.VENDOR),
        rendererMasked: gl.getParameter(gl.RENDERER),
        maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE),
        maxRenderBufferSize: gl.getParameter(gl.MAX_RENDERBUFFER_SIZE),
        maxViewportDims: gl.getParameter(gl.MAX_VIEWPORT_DIMS),
        maxTextureImageUnits: gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS),
        maxVertexTextureImageUnits: gl.getParameter(gl.MAX_VERTEX_TEXTURE_IMAGE_UNITS),
        maxCombinedTextureImageUnits: gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS),
        maxVertexAttribs: gl.getParameter(gl.MAX_VERTEX_ATTRIBS),
        maxVaryingVectors: gl.getParameter(gl.MAX_VARYING_VECTORS),
        maxVertexUniformVectors: gl.getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS),
        maxFragmentUniformVectors: gl.getParameter(gl.MAX_FRAGMENT_UNIFORM_VECTORS),
        aliasedLineWidthRange: gl.getParameter(gl.ALIASED_LINE_WIDTH_RANGE),
        aliasedPointSizeRange: gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE),
        extensions: gl.getSupportedExtensions()
      };
    } catch (e) {
      return {
        supported: false,
        error: e.message
      };
    }
  }

  _getCanvasFingerprint() {
    try {
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      
      // Set canvas size
      canvas.width = 240;
      canvas.height = 60;
      
      // Draw background
      ctx.fillStyle = 'rgb(240, 240, 240)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      
      // Draw text
      ctx.fillStyle = 'rgb(0, 0, 0)';
      ctx.font = '18px Arial';
      ctx.fillText('Canvas Fingerprint', 10, 20);
      
      // Draw shapes
      ctx.strokeStyle = 'rgb(255, 0, 0)';
      ctx.beginPath();
      ctx.arc(50, 40, 15, 0, Math.PI * 2, true);
      ctx.stroke();
      
      // Draw gradient
      const gradient = ctx.createLinearGradient(0, 0, canvas.width, 0);
      gradient.addColorStop(0, 'red');
      gradient.addColorStop(0.5, 'green');
      gradient.addColorStop(1, 'blue');
      ctx.fillStyle = gradient;
      ctx.fillRect(100, 30, 100, 20);
      
      // Get image data
      const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      
      // Create a hash of the image data
      let hash = 0;
      for (let i = 0; i < imageData.length; i++) {
        hash = ((hash << 5) - hash) + imageData[i];
        hash = hash & hash; // Convert to 32bit integer
      }
      
      return {
        width: canvas.width,
        height: canvas.height,
        dataUrl: canvas.toDataURL(),
        hash: hash.toString(16)
      };
    } catch (e) {
      return {
        error: e.message
      };
    }
  }

  _getAudioFingerprint() {
    try {
      // Create audio context
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (!AudioContext) {
        return { supported: false };
      }
      
      const audioContext = new AudioContext();
      
      // Create oscillator
      const oscillator = audioContext.createOscillator();
      oscillator.type = 'triangle';
      oscillator.frequency.setValueAtTime(1000, audioContext.currentTime);
      
      // Create analyser
      const analyser = audioContext.createAnalyser();
      analyser.fftSize = 256;
      
      // Create script processor
      const scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);
      
      // Connect nodes
      oscillator.connect(analyser);
      analyser.connect(scriptProcessor);
      scriptProcessor.connect(audioContext.destination);
      
      // Start oscillator
      oscillator.start(0);
      
      // Process audio data
      const audioData = [];
      scriptProcessor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        audioData.push(Array.from(input));
      };
      
      // Stop after a short time
      setTimeout(() => {
        oscillator.stop();
        audioContext.close();
      }, 100);
      
      // Create a simple hash of the audio data
      let hash = 0;
      for (let i = 0; i < audioData.length; i++) {
        for (let j = 0; j < audioData[i].length; j++) {
          hash = ((hash << 5) - hash) + audioData[i][j];
          hash = hash & hash; // Convert to 32bit integer
        }
      }
      
      return {
        supported: true,
        sampleRate: audioContext.sampleRate,
        channelCount: audioContext.destination.channelCount,
        hash: hash.toString(16)
      };
    } catch (e) {
      return {
        supported: false,
        error: e.message
      };
    }
  }

  _getTouchSupport() {
    return {
      maxTouchPoints: navigator.maxTouchPoints || 0,
      touchEvent: 'ontouchstart' in window,
      touchStart: 'ontouchstart' in window,
      touchMove: 'ontouchmove' in window,
      touchEnd: 'touchend' in window,
      touchCancel: 'ontouchcancel' in window,
      pointerEvent: 'onpointerdown' in window,
      pointerMove: 'onpointermove' in window,
      pointerUp: 'onpointerup' in window,
      pointerCancel: 'onpointercancel' in window,
      pointerOver: 'onpointerover' in window,
      pointerOut: 'onpointerout' in window,
      pointerEnter: 'onpointerenter' in window,
      pointerLeave: 'onpointerleave' in window
    };
  }

  _getMediaDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      return { supported: false };
    }
    
    return {
      supported: true,
      // Note: In a real implementation, you would call enumerateDevices() here
      // and process the results, but that requires user permission
      hasPermission: 'permissions' in navigator ? 'unknown' : 'not_supported',
      devices: []
    };
  }

  _getStorageInfo() {
    const result = {
      localStorage: {
        supported: 'localStorage' in window,
        quota: 0,
        usage: 0,
        remaining: 0
      },
      sessionStorage: {
        supported: 'sessionStorage' in window,
        quota: 0,
        usage: 0,
        remaining: 0
      },
      indexedDB: {
        supported: 'indexedDB' in window,
        databases: []
      },
      cache: {
        supported: 'caches' in window,
        keys: []
      }
    };
    
    // Calculate localStorage usage
    if (result.localStorage.supported) {
      try {
        let total = 0;
        for (const key in localStorage) {
          if (localStorage.hasOwnProperty(key)) {
            total += (localStorage[key].length + key.length) * 2; // Approximate size in bytes
          }
        }
        
        result.localStorage.usage = total;
        result.localStorage.quota = 5 * 1024 * 1024; // Standard quota is 5MB
        result.localStorage.remaining = Math.max(0, result.localStorage.quota - total);
      } catch (e) {
        result.localStorage.error = e.message;
      }
    }
    
    // Calculate sessionStorage usage (similar to localStorage)
    if (result.sessionStorage.supported) {
      try {
        let total = 0;
        for (const key in sessionStorage) {
          if (sessionStorage.hasOwnProperty(key)) {
            total += (sessionStorage[key].length + key.length) * 2; // Approximate size in bytes
          }
        }
        
        result.sessionStorage.usage = total;
        result.sessionStorage.quota = 5 * 1024 * 1024; // Standard quota is 5MB
        result.sessionStorage.remaining = Math.max(0, result.sessionStorage.quota - total);
      } catch (e) {
        result.sessionStorage.error = e.message;
      }
    }
    
    // Get IndexedDB databases (simplified)
    if (result.indexedDB.supported) {
      // In a real implementation, you would use indexedDB.databases() if available
      // or open a connection to each database to get its name and version
      result.indexedDB.databases = [];
    }
    
    // Get Cache API caches (simplified)
    if (result.cache.supported) {
      // In a real implementation, you would use caches.keys() to get cache names
      // and then cache.match() to get cache contents
      result.cache.keys = [];
    }
    
    return result;
  }

  _getPermissions() {
    const result = {};
    
    // Check various permissions (simplified)
    const permissionsToCheck = [
      'geolocation',
      'notifications',
      'push',
      'midi',
      'camera',
      'microphone',
      'speaker',
      'device-info',
      'background-sync',
      'bluetooth',
      'persistent-storage',
      'ambient-light-sensor',
      'accelerometer',
      'gyroscope',
      'magnetometer',
      'clipboard-read',
      'clipboard-write',
      'payment-handler'
    ];
    
    permissionsToCheck.forEach(permission => {
      result[permission] = {
        supported: permission in navigator,
        state: 'unknown'
      };
    });
    
    // Check if Permissions API is supported
    if ('permissions' in navigator) {
      // In a real implementation, you would query each permission
      // using navigator.permissions.query({name: permission})
    }
    
    return result;
  }

  _detectFeatures() {
    // Detect various browser features
    return {
      // HTML5 Features
      canvas: 'getContext' in document.createElement('canvas'),
      webgl: (() => {
        try {
          const canvas = document.createElement('canvas');
          return !!(window.WebGLRenderingContext && 
                   (canvas.getContext('webgl') || canvas.getContext('experimental-webgl')));
        } catch (e) {
          return false;
        }
      })(),
      webgl2: (() => {
        try {
          const canvas = document.createElement('canvas');
          return !!(window.WebGL2RenderingContext && canvas.getContext('webgl2'));
        } catch (e) {
          return false;
        }
      })(),
      webaudio: 'AudioContext' in window || 'webkitAudioContext' in window,
      serviceWorker: 'serviceWorker' in navigator,
      pushManager: 'PushManager' in window,
      notifications: 'Notification' in window,
      geolocation: 'geolocation' in navigator,
      vibrate: 'vibrate' in navigator,
      battery: 'getBattery' in navigator || 'battery' in navigator,
      connection: 'connection' in navigator || 'mozConnection' in navigator || 'webkitConnection' in navigator,
      
      // CSS Features
      flexbox: 'flexWrap' in document.documentElement.style,
      grid: 'grid' in document.documentElement.style,
      backdropFilter: 'backdropFilter' in document.documentElement.style || 
                     'webkitBackdropFilter' in document.documentElement.style,
      
      // JavaScript Features
      promises: 'Promise' in window,
      fetch: 'fetch' in window,
      webWorkers: 'Worker' in window,
      sharedWorkers: 'SharedWorker' in window,
      webSockets: 'WebSocket' in window,
      indexedDB: 'indexedDB' in window,
      webSQL: 'openDatabase' in window,
      fileSystem: 'requestFileSystem' in window || 'webkitRequestFileSystem' in window,
      
      // API Features
      intl: 'Intl' in window,
      intersectionObserver: 'IntersectionObserver' in window,
      mutationObserver: 'MutationObserver' in window,
      performanceObserver: 'PerformanceObserver' in window,
      resizeObserver: 'ResizeObserver' in window,
      
      // Media Features
      mediaDevices: 'mediaDevices' in navigator,
      getUserMedia: 'getUserMedia' in navigator.mediaDevices || 
                   'webkitGetUserMedia' in navigator || 
                   'mozGetUserMedia' in navigator || 
                   'msGetUserMedia' in navigator,
      
      // Storage Features
      localStorage: 'localStorage' in window,
      sessionStorage: 'sessionStorage' in window,
      cookies: 'cookie' in document,
      
      // Device Features
      touchEvents: 'ontouchstart' in window || 
                  (window.DocumentTouch && document instanceof window.DocumentTouch) ||
                  navigator.maxTouchPoints > 0 ||
                  window.navigator.msMaxTouchPoints > 0,
      deviceOrientation: 'DeviceOrientationEvent' in window,
      deviceMotion: 'DeviceMotionEvent' in window,
      
      // Input Features
      inputTypes: (() => {
        const input = document.createElement('input');
        return {
          color: input.type === 'color',
          date: input.type === 'date',
          datetime: input.type === 'datetime',
          'datetime-local': input.type === 'datetime-local',
          email: input.type === 'email',
          month: input.type === 'month',
          number: input.type === 'number',
          range: input.type === 'range',
          search: input.type === 'search',
          tel: input.type === 'tel',
          time: input.type === 'time',
          url: input.type === 'url',
          week: input.type === 'week'
        };
      })(),
      
      // Other Features
      webComponents: 'customElements' in window,
      shadowDom: 'attachShadow' in document.createElement('div'),
      template: 'content' in document.createElement('template'),
      classList: 'classList' in document.documentElement,
      dataset: 'dataset' in document.documentElement,
      history: 'pushState' in window.history,
      requestAnimationFrame: 'requestAnimationFrame' in window,
      requestIdleCallback: 'requestIdleCallback' in window,
      performance: 'performance' in window,
      performanceTiming: 'timing' in performance,
      performanceNavigation: 'navigation' in performance,
      performanceMemory: 'memory' in performance,
      
      // Security Features
      crypto: 'crypto' in window,
      subtleCrypto: 'subtle' in (window.crypto || {}),
      getRandomValues: 'getRandomValues' in (window.crypto || window.msCrypto || {}),
      
      // Browser Extensions
      adBlock: this._detectAdBlock(),
      ghostery: 'ghostery' in window,
      uBlock: 'uBlock' in window,
      adblock: 'adblock' in window,
      adblockplus: 'abp' in window
    };
  }

  _getPerformanceInfo() {
    if (!window.performance) return {};
    
    const timing = window.performance.timing || {};
    const navigation = window.performance.navigation || {};
    const memory = window.performance.memory || {};
    
    return {
      timing: {
        navigationStart: timing.navigationStart,
        unloadEventStart: timing.unloadEventStart,
        unloadEventEnd: timing.unloadEventEnd,
        redirectStart: timing.redirectStart,
        redirectEnd: timing.redirectEnd,
        fetchStart: timing.fetchStart,
        domainLookupStart: timing.domainLookupStart,
        domainLookupEnd: timing.domainLookupEnd,
        connectStart: timing.connectStart,
        connectEnd: timing.connectEnd,
        secureConnectionStart: timing.secureConnectionStart,
        requestStart: timing.requestStart,
        responseStart: timing.responseStart,
        responseEnd: timing.responseEnd,
        domLoading: timing.domLoading,
        domInteractive: timing.domInteractive,
        domContentLoadedEventStart: timing.domContentLoadedEventStart,
        domContentLoadedEventEnd: timing.domContentLoadedEventEnd,
        domComplete: timing.domComplete,
        loadEventStart: timing.loadEventStart,
        loadEventEnd: timing.loadEventEnd
      },
      navigation: {
        type: navigation.type,
        redirectCount: navigation.redirectCount
      },
      memory: {
        jsHeapSizeLimit: memory.jsHeapSizeLimit,
        totalJSHeapSize: memory.totalJSHeapSize,
        usedJSHeapSize: memory.usedJSHeapSize
      },
      now: performance.now(),
      timeOrigin: performance.timeOrigin
    };
  }

  _detectAdBlock() {
    // Create a test element
    const test = document.createElement('div');
    test.innerHTML = '&nbsp;';
    test.className = 'pub_300x250 pub_300x250m pub_728x90 text-ad textAd text_ad text_ads text-ads text-ad-links';
    test.style.cssText = 'width: 1px !important; height: 1px !important; position: absolute !important; left: -10000px !important; top: -1000px !important;';
    
    // Add to document
    document.body.appendChild(test);
    
    // Check if the element is hidden
    let isBlocked = false;
    
    if (test.offsetParent === null || 
        test.offsetHeight === 0 || 
        test.offsetLeft === 0 || 
        test.offsetTop === 0 || 
        test.offsetWidth === 0 || 
        test.clientHeight === 0 || 
        test.clientWidth === 0) {
      isBlocked = true;
    }
    
    // Check computed style
    const style = window.getComputedStyle ? window.getComputedStyle(test) : null;
    if (style && (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0')) {
      isBlocked = true;
    }
    
    // Clean up
    document.body.removeChild(test);
    
    // Additional check for common ad blocker patterns
    const blockedUrls = [
      'adserver.example.com',
      'doubleclick.net',
      'googlesyndication.com',
      'pagead2.googlesyndication.com',
      'ad.doubleclick.net',
      'adservice.google.com',
      'googleadservices.com',
      'googletagservices.com',
      '2mdn.net',
      'adnxs.com',
      'amazon-adsystem.com',
      'adform.net',
      'adtechus.com',
      'advertising.com',
      'atdmt.com',
      'bluekai.com',
      'casalemedia.com',
      'dotomi.com',
      'doubleverify.com',
      'exelator.com',
      'eyeota.net',
      'fwmrm.net',
      'imrworldwide.com',
      'krxd.net',
      'mathtag.com',
      'media.net',
      'moatads.com',
      'mookie1.com',
      'outbrain.com',
      'quantserve.com',
      'rfihub.com',
      'rlcdn.com',
      'rubiconproject.com',
      'scorecardresearch.com',
      'simpli.fi',
      'sonobi.com',
      'spotxchange.com',
      'taboola.com',
      'tapad.com',
      'tremorhub.com',
      'turn.com',
      'yieldmo.com',
      'yieldoptimizer.com',
      'zedo.com',
      'adzerk.net',
      'ampproject.org',
      'outbrainimg.com',
      'outbrain.com',
      'taboola.com',
      'taboola.net',
      'taboola.com',
      'taboola.com',
      'taboola.com',
      'taboola.com'
    ];
    
    // Check if any blocked URLs are in the page
    const scripts = document.getElementsByTagName('script');
    for (let i = 0; i < scripts.length; i++) {
      const src = scripts[i].src;
      if (src) {
        for (let j = 0; j < blockedUrls.length; j++) {
          if (src.indexOf(blockedUrls[j]) > -1) {
            isBlocked = true;
            break;
          }
        }
      }
    }
    
    return isBlocked;
  }

  _throttle(func, limit) {
    let inThrottle;
    let lastFunc;
    let lastRan;
    
    return function() {
      const context = this;
      const args = arguments;
      
      if (!inThrottle) {
        func.apply(context, args);
        lastRan = Date.now();
        inThrottle = true;
      } else {
        clearTimeout(lastFunc);
        lastFunc = setTimeout(function() {
          if ((Date.now() - lastRan) >= limit) {
            func.apply(context, args);
            lastRan = Date.now();
          }
        }, limit - (Date.now() - lastRan));
      }
    };
  }

  _log(...args) {
    if (this.config.debug) {
      console.log('[BehavioralTracker]', ...args);
    }
  }
}

// Export for different module systems
if (typeof module !== 'undefined' && module.exports) {
  // Node.js/CommonJS
  module.exports = BehavioralTracker;
} else if (typeof define === 'function' && define.amd) {
  // AMD
  define([], function() {
    return BehavioralTracker;
  });
} else {
  // Browser globals
  window.BehavioralTracker = BehavioralTracker;
}

// Auto-initialize if data-behavioral-track attribute is present
document.addEventListener('DOMContentLoaded', function() {
  const elements = document.querySelectorAll('[data-behavioral-track]');
  
  elements.forEach(function(element) {
    const config = {};
    const configAttr = element.getAttribute('data-behavioral-track');
    
    try {
      if (configAttr) {
        Object.assign(config, JSON.parse(configAttr));
      }
    } catch (e) {
      console.error('Invalid behavioral tracking configuration:', e);
    }
    
    const tracker = new BehavioralTracker(config);
    tracker.start();
    
    // Store tracker instance on the element
    element._behavioralTracker = tracker;
  });
});
