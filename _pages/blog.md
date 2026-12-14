---
layout: default
permalink: /blog/
title: Blog
nav: true
nav_order: 5
---

{% include sn-assets.liquid %}

{% assign papers = site.posts | where: "kind", "paper" | sort: "date" | reverse %}
{% assign posts = site.posts | where_exp: "p", "p.kind != 'paper'" | sort: "date" | reverse %}

<div class="sn sn-wide">
  <header class="sn-hero">
    <div class="sn-kicker">Blog</div>
    <h1>{{ site.blog_name }}</h1>
    <div class="sn-intro"><p>{{ site.blog_description }}</p></div>
    {% if site.display_categories.size > 0 %}
      <div class="sn-meta">
        {% for category in site.display_categories %}
          <a class="sn-tag" href="{{ category | slugify | prepend: '/blog/category/' | relative_url }}">{{ category }}</a>
        {% endfor %}
      </div>
    {% endif %}
  </header>

  <div class="sn-section-h">
    <h2>Paper Review</h2>
    <span>Legged locomotion learning</span>
  </div>
  {% if papers.size > 0 %}
    <div class="sn-grid">
      {% for note in papers %}
        {% capture paper_tag %}{{ note.authors_short }} {{ note.year }}{% endcapture %}
        {% include sn-card.liquid note=note placeholder=note.year tag=paper_tag tag_class="paper" meta=note.venue %}
      {% endfor %}
    </div>
  {% else %}
    <p class="sn-empty">Coming soon.</p>
  {% endif %}

  <div class="sn-section-h">
    <h2>Posts</h2>
    <span>Notes on ML, robotics and tools</span>
  </div>
  <div class="sn-grid">
    {% for note in posts %}
      {% capture date_txt %}{{ note.date | date: "%b %-d, %Y" }}{% endcapture %}
      {% capture year_txt %}{{ note.date | date: "%Y" }}{% endcapture %}
      {% include sn-card.liquid note=note placeholder=year_txt tag=note.categories.first meta=date_txt %}
    {% endfor %}
  </div>
</div>
