(function () {
    "use strict";
    var card = document.getElementById("summary-card");
    if (!card) return;

    // While the job runs, poll its status and reload once it has finished.
    var status = card.dataset.status;
    if (status === "pending" || status === "processing") {
        var progressText = document.getElementById("progress-text");
        var poll = function () {
            fetch(card.dataset.statusUrl, { headers: { "Accept": "application/json" } })
                .then(function (r) { return r.json(); })
                .then(function (data) {
                    if (data.finished) { window.location.reload(); return; }
                    if (data.progress && progressText) progressText.textContent = data.progress;
                    setTimeout(poll, 2000);
                })
                .catch(function () { setTimeout(poll, 5000); });
        };
        setTimeout(poll, 1500);
        return;
    }

    var tokenInput = document.querySelector("input[name=csrfmiddlewaretoken]");
    var csrf = function () { return tokenInput ? tokenInput.value : ""; };

    // Page citations: fetch the cited page and highlight the evidence sentences in it.
    var viewer = document.getElementById("page-viewer");
    var pageCache = {};
    var escapeRegExp = function (text) { return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); };

    // Character ranges of page text that match one of the quote's sentences (whitespace-insensitive).
    var findRanges = function (text, quote) {
        var ranges = [];
        (quote || "").split(/ \.\.\. | \| /).forEach(function (piece) {
            piece.split(/(?<=[.!?])\s+/).forEach(function (sentence) {
                var words = sentence.trim().split(/\s+/).filter(Boolean);
                if (words.length < 3) return;
                var match = new RegExp(words.map(escapeRegExp).join("\\s+")).exec(text);
                if (match) ranges.push([match.index, match.index + match[0].length]);
            });
        });
        return ranges.sort(function (a, b) { return a[0] - b[0]; });
    };

    // Render page text safely (text nodes only) with <mark> around the evidence.
    var renderPage = function (container, text, quote) {
        container.textContent = "";
        var position = 0, firstMark = null;
        findRanges(text, quote).forEach(function (range) {
            if (range[0] < position) return;
            container.appendChild(document.createTextNode(text.slice(position, range[0])));
            var mark = document.createElement("mark");
            mark.textContent = text.slice(range[0], range[1]);
            container.appendChild(mark);
            firstMark = firstMark || mark;
            position = range[1];
        });
        container.appendChild(document.createTextNode(text.slice(position)));
        if (firstMark) firstMark.scrollIntoView({ block: "nearest" });
    };

    var showPage = function (number, quote, chip) {
        if (!viewer) return;
        var body = document.getElementById("page-viewer-text");
        document.querySelectorAll(".cite.active").forEach(function (el) { el.classList.remove("active"); });
        if (chip) chip.classList.add("active");
        var title = document.getElementById("page-viewer-title");
        title.textContent = "Page " + number;
        viewer.hidden = false;
        var draw = function (data) {
            title.textContent = "Page " + number + (data.translated ? " (English translation)" : "");
            renderPage(body, data.text, quote);
        };
        if (pageCache[number] !== undefined) { draw(pageCache[number]); return; }
        body.textContent = "Loading…";
        fetch(viewer.dataset.pagesUrl + number + "/", { headers: { "Accept": "application/json" } })
            .then(function (r) { if (!r.ok) throw new Error(); return r.json(); })
            .then(function (data) { pageCache[number] = data; draw(data); })
            .catch(function () { body.textContent = "Could not load this page."; });
    };

    document.addEventListener("click", function (event) {
        var chip = event.target.closest(".cite");
        if (chip) showPage(chip.dataset.page, chip.dataset.quote, chip);
    });
    if (viewer) {
        document.getElementById("page-viewer-close").addEventListener("click", function () {
            viewer.hidden = true;
            document.querySelectorAll(".cite.active").forEach(function (el) { el.classList.remove("active"); });
        });
    }

    // Ask the document.
    var askForm = document.getElementById("ask-form");
    if (askForm) {
        var askBox = document.getElementById("ask-answer");
        var askButton = document.getElementById("ask-button");
        askForm.addEventListener("submit", function (event) {
            event.preventDefault();
            var question = document.getElementById("ask-input").value.trim();
            if (!question) return;
            askButton.disabled = true;
            askButton.textContent = "Thinking…";
            askBox.hidden = false;
            askBox.className = "ask-answer";
            askBox.textContent = "Searching the document…";
            var body = new FormData();
            body.append("question", question);
            fetch(askForm.dataset.action, { method: "POST", body: body,
                                            headers: { "X-CSRFToken": csrf(), "Accept": "application/json" } })
                .then(function (r) { return r.json().then(function (data) { return { ok: r.ok, data: data }; }); })
                .then(function (res) {
                    askBox.textContent = "";
                    if (!res.ok) {
                        askBox.className = "ask-answer error-text";
                        askBox.textContent = res.data.error || "Request failed.";
                        return;
                    }
                    var answer = document.createElement("p");
                    answer.className = res.data.answerable ? "answer" : "answer not-found";
                    answer.textContent = res.data.answer;
                    res.data.citations.forEach(function (c) {
                        var chip = document.createElement("button");
                        chip.type = "button";
                        chip.className = "cite";
                        chip.dataset.page = c.page;
                        chip.dataset.quote = c.quote;
                        chip.textContent = "p." + c.page;
                        answer.appendChild(chip);
                    });
                    askBox.appendChild(answer);
                    var first = res.data.citations[0];
                    if (first && first.quote && first.quote !== res.data.answer) {
                        var quote = document.createElement("p");
                        quote.className = "muted small quote";
                        quote.textContent = "“" + first.quote + "” (page " + first.page + ")";
                        askBox.appendChild(quote);
                    }
                    if (!res.data.answerable && res.data.reason) {
                        var why = document.createElement("p");
                        why.className = "muted small";
                        why.textContent = "Why: " + res.data.reason + ".";
                        askBox.appendChild(why);
                    }
                })
                .catch(function () {
                    askBox.className = "ask-answer error-text";
                    askBox.textContent = "Network error: the server could not be reached.";
                })
                .finally(function () { askButton.disabled = false; askButton.textContent = "Ask"; });
        });
    }


    var resultBox = document.getElementById("ai-result");
    var resultTitle = document.getElementById("ai-title");
    var resultText = document.getElementById("ai-text");

    document.querySelectorAll("button[data-action]").forEach(function (button) {
        button.addEventListener("click", function () {
            var label = button.textContent;
            button.disabled = true;
            button.textContent = "Working…";
            resultBox.hidden = false;
            resultTitle.textContent = button.dataset.title;
            resultText.className = "";
            resultText.textContent = "Generating…";
            fetch(button.dataset.action, {
                method: "POST",
                headers: { "X-CSRFToken": csrf(), "Accept": "application/json" }
            })
                .then(function (r) { return r.json().then(function (data) { return { ok: r.ok, data: data }; }); })
                .then(function (res) {
                    if (res.ok) {
                        resultText.textContent = res.data.result;
                    } else {
                        resultText.className = "error-text";
                        resultText.textContent = res.data.error || "Request failed.";
                    }
                })
                .catch(function () {
                    resultText.className = "error-text";
                    resultText.textContent = "Network error: the server could not be reached.";
                })
                .finally(function () {
                    button.disabled = false;
                    button.textContent = label;
                });
        });
    });
})();
