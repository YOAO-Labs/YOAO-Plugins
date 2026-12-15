FROM node:22-alpine

LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"notification_channel","plugin_id":"yoao-dingtalk-dm","version":"1.0.0","display_name":"钉钉企业通知","description":"通过钉钉企业内部应用机器人向已绑定员工 UserId 的平台成员发送脱敏任务与作业通知卡片。","homepage":"https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/notification-channel/dingtalk-dm","publisher":"YOAO Labs","license":"MIT","protocol_version":"yoao-notification-channel/v1","entrypoint":["node","/app/src/server.mjs"],"capabilities":["deliver","verify_address"],"resource":{"memory_mb":128},"extension":{"channel_id":"dingtalk_dm","address_schema":{"type":"object","additionalProperties":false,"required":["user_id"],"properties":{"user_id":{"type":"string","title":"钉钉员工 UserId","description":"组织通讯录中的员工 UserId（可在钉钉管理后台通讯录成员详情中查看）。","placeholder":"manager1234","minLength":1,"maxLength":128}}},"config_schema":{"type":"object","additionalProperties":false,"required":["app_key","app_secret","robot_code"],"properties":{"app_key":{"type":"string","title":"钉钉应用 AppKey","description":"钉钉开放平台企业内部应用的 AppKey（Client ID）。","env":"DINGTALK_APP_KEY","placeholder":"dingxxxxxxxxxxxx","minLength":4,"maxLength":128},"app_secret":{"type":"string","title":"钉钉应用 AppSecret","description":"企业内部应用密钥（Client Secret），由部署节点以只读密钥文件注入。","env":"DINGTALK_APP_SECRET","secret":true,"file_env":"DINGTALK_APP_SECRET_FILE","minLength":8,"maxLength":256},"robot_code":{"type":"string","title":"机器人 RobotCode","description":"企业内部应用启用机器人能力后对应的 RobotCode（通常与 AppKey 一致）。","env":"DINGTALK_ROBOT_CODE","placeholder":"dingxxxxxxxxxxxx","minLength":4,"maxLength":128},"public_base_url":{"type":"string","title":"YOAO 平台访问根地址","description":"用于生成卡片中的任务跳转链接。","env":"YOAO_PUBLIC_BASE_URL","placeholder":"https://yoao.example.com","default_from_host":"public_base_url","maxLength":255}}},"allowed_egress_hosts":["api.dingtalk.com"]}}'

WORKDIR /app
COPY package.json manifest.json ./
COPY src ./src

ENV NODE_ENV=production \
    YOAO_CHANNEL_HOST=0.0.0.0 \
    YOAO_CHANNEL_PORT=8090

USER node
EXPOSE 8090

ENTRYPOINT ["node", "/app/src/server.mjs"]
