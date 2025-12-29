{# Standard Show Notes Template #}
{# Variables: title, episode_number, date, description, hosts, guests, key_takeaways, timestamps, links, subscribe_links #}

# {{ title }}

{% if episode_number %}**Episode {{ episode_number }}**{% endif %}{% if date %} | {{ date }}{% endif %}

---

## About This Episode

{{ description | default("Episode description goes here.") }}

{% if hosts %}
**Host{% if hosts | length > 1 %}s{% endif %}:** {{ hosts | join(", ") }}
{% endif %}

{% if guests %}
**Guest{% if guests | length > 1 %}s{% endif %}:** {{ guests | join(", ") }}
{% endif %}

{% if duration %}
**Duration:** {{ duration }}
{% endif %}

---

## Key Takeaways

{% if key_takeaways %}
{% for takeaway in key_takeaways %}
- {{ takeaway }}
{% endfor %}
{% else %}
- Key takeaway 1
- Key takeaway 2
- Key takeaway 3
{% endif %}

---

## Episode Timestamps

{% if timestamps %}
{% for ts in timestamps %}
- **{{ ts.time }}** - {{ ts.description }}
{% endfor %}
{% else %}
- **00:00** - Introduction
- **02:00** - Topic overview
- **05:00** - Main discussion
- **20:00** - Key insights
- **25:00** - Wrap-up and final thoughts
{% endif %}

---

## Links & Resources

{% if links %}
{% for link in links %}
- [{{ link.title }}]({{ link.url }}){% if link.description %} - {{ link.description }}{% endif %}

{% endfor %}
{% else %}
- [Resource 1](https://example.com) - Description
- [Resource 2](https://example.com) - Description
{% endif %}

---

## Subscribe & Follow

{% if subscribe_links %}
{% for platform, url in subscribe_links.items() %}
- [{{ platform }}]({{ url }})
{% endfor %}
{% else %}
- [Apple Podcasts](#)
- [Spotify](#)
- [Google Podcasts](#)
- [RSS Feed](#)
{% endif %}

---

{% if social %}
## Connect With Us

{% for platform, handle in social.items() %}
- **{{ platform }}:** {{ handle }}
{% endfor %}
{% endif %}

{% if transcript_available %}
---

## Transcript

A full transcript is available [here]({{ transcript_url | default("#") }}).
{% endif %}

---

*If you enjoyed this episode, please leave a review and share it with others who might find it valuable!*
