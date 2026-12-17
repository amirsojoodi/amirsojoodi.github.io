---
layout: single
title: "Contact"
excerpt: "Get in touch"
permalink: /contact/
author_profile: true
---

Have a question or want to get in touch? Fill in the form below and I'll get back to you.

<form id="contact-form" action="https://formspree.io/f/xzegapdz" method="POST">
  <p>
    <label for="name">Name</label><br>
    <input type="text" id="name" name="name" required style="width:100%">
  </p>
  <p>
    <label for="email">Email</label><br>
    <input type="email" id="email" name="email" required style="width:100%">
  </p>
  <p>
    <label for="message">Message</label><br>
    <textarea id="message" name="message" rows="7" required style="width:100%"></textarea>
  </p>
  <!-- honeypot: real visitors never see or fill this; bots do -->
  <input type="text" name="_gotcha" tabindex="-1" autocomplete="off" style="display:none">
  <input type="hidden" name="_subject" value="New message from amirsojoodi.github.io">
  <button type="submit" class="btn btn--primary">Send message</button>
  <span id="contact-status" role="status" style="margin-left:1em"></span>
</form>

<script>
  /* Submit in the background so visitors stay on this page.
     Without JavaScript the form still works: it posts to Formspree normally.
     Use block comments only: HTML compression joins lines. */
  document.getElementById("contact-form").addEventListener("submit", async function (e) {
    e.preventDefault();
    var form = e.target, status = document.getElementById("contact-status");
    status.textContent = "Sending...";
    try {
      var res = await fetch(form.action, {
        method: "POST",
        body: new FormData(form),
        headers: { Accept: "application/json" }
      });
      if (res.ok) {
        form.reset();
        status.textContent = "Thanks! Your message has been sent.";
      } else {
        status.textContent = "Something went wrong. Please try again, or email me directly.";
      }
    } catch (err) {
      status.textContent = "Network error. Please try again, or email me directly.";
    }
  });
</script>
