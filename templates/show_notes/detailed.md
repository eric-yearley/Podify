{# Detailed Show Notes Template #}
{# Variables: title, episode_number, date, description, hosts, guests, guest_bios, key_takeaways, timestamps, quotes, transcript_excerpts, resources, credits, links, subscribe_links #}

# {{ title }}

{% if episode_number %}**Episode {{ episode_number }}**{% endif %}{% if date %} | **Published:** {{ date }}{% endif %}

{% if tags %}
**Tags:** {{ tags | join(" | ") }}
{% endif %}

---

## Episode Overview

{{ description | default("A detailed episode description goes here.") }}

{% if summary %}
### Summary

{{ summary }}
{% endif %}

---

## Host{% if hosts | length > 1 %}s{% endif %} & Guest{% if guests | length > 1 %}s{% endif %}

{% if hosts %}
### Host{% if hosts | length > 1 %}s{% endif %}

{% for host in hosts %}
**{{ host.name | default(host) }}**{% if host.title %} - {{ host.title }}{% endif %}

{% if host.bio %}
{{ host.bio }}
{% endif %}
{% endfor %}
{% endif %}

{% if guests %}
### Featured Guest{% if guests | length > 1 %}s{% endif %}

{% for guest in guests %}
**{{ guest.name | default(guest) }}**{% if guest.title %} - {{ guest.title }}{% endif %}

{% if guest.bio %}
{{ guest.bio }}
{% endif %}

{% if guest.links %}
- {% for link in guest.links %}[{{ link.platform }}]({{ link.url }}){% if not loop.last %} | {% endif %}{% endfor %}

{% endif %}
{% endfor %}
{% endif %}

---

## Key Takeaways

{% if key_takeaways %}
{% for takeaway in key_takeaways %}
### {{ loop.index }}. {{ takeaway.title | default(takeaway) }}

{% if takeaway.description %}
{{ takeaway.description }}
{% endif %}

{% endfor %}
{% else %}
1. **Key Takeaway One** - Description
2. **Key Takeaway Two** - Description
3. **Key Takeaway Three** - Description
{% endif %}

---

## Detailed Timestamps

{% if timestamps %}
| Time | Section | Description |
|------|---------|-------------|
{% for ts in timestamps %}
| {{ ts.time }} | {{ ts.section | default("") }} | {{ ts.description }} |
{% endfor %}
{% else %}
| Time | Section | Description |
|------|---------|-------------|
| 00:00 | Intro | Welcome and episode overview |
| 02:00 | Background | Context and setup |
| 05:00 | Main Topic | Deep dive into the subject |
| 15:00 | Discussion | Analysis and insights |
| 25:00 | Takeaways | Key lessons learned |
| 28:00 | Outro | Wrap-up and next steps |
{% endif %}

---

{% if quotes %}
## Notable Quotes

{% for quote in quotes %}
> "{{ quote.text }}"
>
> {% if quote.speaker %}**- {{ quote.speaker }}**{% endif %}{% if quote.timestamp %} ({{ quote.timestamp }}){% endif %}

{% endfor %}
{% endif %}

---

{% if transcript_excerpts %}
## Transcript Excerpts

{% for excerpt in transcript_excerpts %}
### {{ excerpt.title | default("Excerpt " + loop.index|string) }}

{% if excerpt.timestamp %}*{{ excerpt.timestamp }}*{% endif %}

{{ excerpt.content }}

{% endfor %}
{% endif %}

---

## Resources & References

{% if resources %}
### Books & Publications

{% for resource in resources if resource.type == "book" %}
- **{{ resource.title }}** by {{ resource.author | default("Author") }}{% if resource.url %} - [Link]({{ resource.url }}){% endif %}
{% endfor %}

### Articles & Papers

{% for resource in resources if resource.type == "article" or resource.type == "paper" %}
- [{{ resource.title }}]({{ resource.url | default("#") }}){% if resource.author %} by {{ resource.author }}{% endif %}
{% endfor %}

### Tools & Software

{% for resource in resources if resource.type == "tool" or resource.type == "software" %}
- [{{ resource.title }}]({{ resource.url | default("#") }}) - {{ resource.description | default("") }}
{% endfor %}

### Websites & Online Resources

{% for resource in resources if resource.type == "website" or resource.type == "link" %}
- [{{ resource.title }}]({{ resource.url | default("#") }})
{% endfor %}

{% else %}
### Books & Publications
- *Book Title* by Author Name

### Articles & Papers
- [Article Title](https://example.com)

### Tools & Software
- [Tool Name](https://example.com) - Description

### Websites & Online Resources
- [Resource Name](https://example.com)
{% endif %}

---

{% if links %}
## Episode Links

{% for link in links %}
- [{{ link.title }}]({{ link.url }}){% if link.description %} - {{ link.description }}{% endif %}

{% endfor %}
{% endif %}

---

## Credits

{% if credits %}
{% for credit in credits %}
- **{{ credit.role }}:** {{ credit.name }}
{% endfor %}
{% else %}
- **Produced by:** [Producer Name]
- **Edited by:** [Editor Name]
- **Music:** [Music Credit]
- **Show Notes:** [Writer Name]
{% endif %}

---

## Subscribe & Support

{% if subscribe_links %}
**Listen on your favorite platform:**

{% for platform, url in subscribe_links.items() %}
- [{{ platform }}]({{ url }})
{% endfor %}
{% else %}
**Listen on your favorite platform:**

- [Apple Podcasts](#)
- [Spotify](#)
- [Google Podcasts](#)
- [Overcast](#)
- [Pocket Casts](#)
- [RSS Feed](#)
{% endif %}

{% if support_links %}
**Support the show:**

{% for method, url in support_links.items() %}
- [{{ method }}]({{ url }})
{% endfor %}
{% endif %}

---

{% if social %}
## Connect With Us

{% for platform, info in social.items() %}
{% if info is mapping %}
- **{{ platform }}:** [@{{ info.handle }}]({{ info.url }})
{% else %}
- **{{ platform }}:** {{ info }}
{% endif %}
{% endfor %}
{% endif %}

---

## Full Transcript

{% if transcript %}
<details>
<summary>Click to expand full transcript</summary>

{{ transcript }}

</details>
{% elif transcript_url %}
[View Full Transcript]({{ transcript_url }})
{% else %}
*Full transcript available upon request.*
{% endif %}

---

## Feedback

Have feedback about this episode? We'd love to hear from you!

{% if feedback_email %}
- **Email:** {{ feedback_email }}
{% endif %}
{% if feedback_form %}
- **Feedback Form:** [Submit Feedback]({{ feedback_form }})
{% endif %}

---

*Thank you for listening! If you found this episode valuable, please consider leaving a review and sharing it with others.*

{% if copyright %}
---

{{ copyright }}
{% else %}
---

*All rights reserved.*
{% endif %}
