FROM node:22-alpine

LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"notification_channel","plugin_id":"yoao-feishu-dm","version":"1.0.0","display_name":"飞书私信","description":"通过飞书自建应用向已绑定 open_id 的平台成员发送脱敏任务与作业卡片通知。","homepage":"https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/notification-channel/feishu-dm","publisher":"yoao","license":"MIT","protocol_version":"yoao-notification-channel/v1","entrypoint":["node","/app/src/server.mjs"],"capabilities":["deliver","verify_address"],"resource":{"memory_mb":128},"extension":{"channel_id":"feishu_dm","address_schema":{"type":"object","title":"飞书接收地址","description":"在飞书开放平台或企业通讯录获取的用户 open_id。","properties":{"open_id":{"type":"string","title":"飞书 Open ID","description":"以 ou_ 开头的飞书用户 open_id","minLength":4,"maxLength":128}},"required":["open_id"],"additionalProperties":false},"config_schema":{"type":"object","additionalProperties":false,"required":["app_id","app_secret"],"properties":{"app_id":{"type":"string","title":"飞书应用 App ID","description":"飞书开放平台企业自建应用的 App ID（以 cli_ 开头）。","env":"FEISHU_APP_ID","placeholder":"cli_a1b2c3d4e5f6","minLength":4,"maxLength":128},"app_secret":{"type":"string","title":"飞书应用 App Secret","description":"企业自建应用密钥，由部署节点以只读密钥文件注入。","env":"FEISHU_APP_SECRET","secret":true,"file_env":"FEISHU_APP_SECRET_FILE","minLength":8,"maxLength":256},"public_base_url":{"type":"string","title":"YOAO 平台访问根地址","description":"用于生成卡片中的任务跳转链接。","env":"YOAO_PUBLIC_BASE_URL","placeholder":"https://yoao.example.com","default_from_host":"public_base_url","maxLength":255}}},"allowed_egress_hosts":["open.feishu.cn"]}}'

WORKDIR /app
COPY package.json manifest.json ./
COPY src ./src

ENV NODE_ENV=production \
    YOAO_CHANNEL_HOST=0.0.0.0 \
    YOAO_CHANNEL_PORT=8090

USER node
EXPOSE 8090

ENTRYPOINT ["node", "/app/src/server.mjs"]
