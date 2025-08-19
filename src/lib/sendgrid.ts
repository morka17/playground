import sgMail from '@sendgrid/mail';
import envConfig from '../config/env.config';



sgMail.setApiKey(envConfig.sendGridApiKey!);

export default sgMail; 