FROM node:22-alpine

WORKDIR /app

COPY --chown=root:root package.json manifest.json ./
COPY --chown=root:root src ./src

LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"format_adapter","plugin_id":"yoao.format.labelme-json","version":"2.0.0","display_name":"LabelMe JSON","description":"Zero-dependency Node.js LabelMe JSON rectangle and polygon format adapter.","homepage":"https://github.com/yoao-ai/yoao-plugins","publisher":"YOAO Official","license":"MIT","protocol_version":"yoao-format-adapter/v2","entrypoint":["node","src/server.mjs"],"capabilities":["import","export"],"resource":{"memory_mb":128},"extension":{"format_id":"labelme-json","adapter_version":"2.0.0","manifest_version":"1","group":"labelme","group_label":"LabelMe","group_description":"LabelMe JSON desktop annotation format.","media_types":["image"],"import":{"accept":[".json"],"options":{"type":"object","additionalProperties":false,"properties":{"ignore_unsupported_shapes":{"type":"boolean","title":"Ignore unsupported shapes","default":true,"description":"Skip shape types other than rectangle and polygon."}}}},"export":{"options":{"type":"object","additionalProperties":false,"properties":{"include_images":{"type":"boolean","title":"Include original images","default":false,"description":"Embed original image files beside exported LabelMe JSON annotations."}}},"includes_media":false},"allowed_egress_hosts":[]}}'

ENV HOST=0.0.0.0
ENV PORT=8092
EXPOSE 8092

USER node
CMD ["node", "src/server.mjs"]
